//! Quick smoke-test: train a dyadic integer network on XOR.
//! Supports shared trainer profiling, epoch-boundary budgets and checkpoints.

#[cfg(test)]
#[path = "../tests/support/trainer_conformance.rs"]
mod trainer_conformance;

use std::{path::Path, time::Duration};

use integers::{
    Dyadic, Tensor,
    nn::{
        Linear, ReLU, Sequential,
        training::{BatchReport, TrainableModel, Trainer, TrainingCheckpoint},
    },
    rng::{restore_rng_state, rng_state, seed_rng},
};

const SHIFT: u32 = 7;
const SEED: u64 = 7477;
const XOR_CONFIG: &str = "xor-training-v1|shift=7|examples=4|batch=2|lr=5";

fn model() -> Sequential {
    let mut model = Sequential::new();
    model.add(Linear::new(2, 8, SHIFT, SHIFT, 31).with_grad_clip(8192));
    model.add(ReLU::new());
    model.add(Linear::new(8, 1, SHIFT, SHIFT, 31).with_grad_clip(8192));
    model
}

struct XorModel(Sequential);

impl TrainableModel for XorModel {
    fn train_batch(
        &mut self,
        inputs: &Tensor,
        labels: &[usize],
        learning_rate_shift: u32,
        profile_layers: bool,
    ) -> Result<BatchReport, String> {
        if inputs.shape != [labels.len(), 2] || labels.is_empty() || labels.iter().any(|&y| y > 1) {
            return Err("invalid XOR batch/labels".into());
        }
        let targets = Tensor::from_vec(
            labels
                .iter()
                .map(|&y| Dyadic::new(if y == 1 { 1 << SHIFT } else { -(1 << SHIFT) }, SHIFT))
                .collect(),
            vec![labels.len(), 1],
        );
        self.0.zero_grad();
        let mut forward_ns = vec![0; self.0.layers.len()];
        let mut backward_ns = vec![0; self.0.layers.len()];
        let mut update_ns = vec![0; self.0.layers.len()];
        let prediction = if profile_layers {
            self.0.forward_batch_timed(inputs, &mut forward_ns)
        } else {
            self.0.forward_batch(inputs)
        };
        let mut gradient = Vec::with_capacity(labels.len());
        let mut loss_sum = 0.0;
        let mut correct = 0;
        for (row, &label) in prediction.iter().zip(labels) {
            let target = Dyadic::new(
                if label == 1 {
                    1 << SHIFT
                } else {
                    -(1 << SHIFT)
                },
                SHIFT,
            );
            let delta = row.data[0].to_f64() - target.to_f64();
            loss_sum += delta * delta;
            correct += usize::from((row.data[0].v > 0) == (label == 1));
            gradient.extend(integers::mse_grad(row.data, &[target]));
        }
        let gradient = Tensor::from_vec(gradient, targets.shape.clone());
        if profile_layers {
            self.0.backward_batch_timed(&gradient, &mut backward_ns);
            self.0.update_timed(learning_rate_shift, &mut update_ns);
        } else {
            self.0.backward_batch(&gradient);
            self.0.update(learning_rate_shift);
        }
        let layer_ns = if profile_layers {
            self.0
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
        self.0.save_training_state()
    }

    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        self.0.load_training_state(state)
    }
}

fn input_data() -> (Tensor, [usize; 4]) {
    let enc = |v: i32| Dyadic::new(v << SHIFT, SHIFT);
    (
        Tensor::from_vec(
            vec![
                enc(1),
                enc(1),
                enc(1),
                enc(-1),
                enc(-1),
                enc(1),
                enc(-1),
                enc(-1),
            ],
            vec![4, 2],
        ),
        [0, 1, 1, 0],
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let epochs = std::env::var("INTEGER_EPOCHS").map_or(Ok(300), |value| value.parse::<usize>())?;
    let profile = std::env::var("INTEGER_PROFILE").is_ok_and(|value| value != "0");
    let budget = std::env::var("INTEGER_TIME_BUDGET_SECS")
        .ok()
        .map(|value| value.parse::<u64>())
        .transpose()?
        .map(Duration::from_secs);
    let checkpoint_path = std::env::var_os("INTEGER_CHECKPOINT_PATH").map(std::path::PathBuf::from);
    let resume = std::env::var("INTEGER_RESUME").is_ok_and(|value| value == "1");

    seed_rng(SEED);
    let mut model = XorModel(model());
    let (inputs, labels) = input_data();
    let order = [0, 1, 2, 3];
    let trainer = Trainer::new(2, budget, profile);
    let first_epoch = if resume {
        let path = checkpoint_path
            .as_deref()
            .ok_or("INTEGER_RESUME=1 requires INTEGER_CHECKPOINT_PATH")?;
        let checkpoint = TrainingCheckpoint::load(path, XOR_CONFIG)?;
        checkpoint.restore(&mut model)?;
        let state = u64::from_le_bytes(checkpoint.sampler_state.as_slice().try_into()?);
        restore_rng_state(state)?;
        checkpoint.next_epoch
    } else {
        0
    };
    let report = trainer.fit_epochs(
        &mut model,
        first_epoch,
        epochs,
        &order,
        &labels,
        5,
        |rows| {
            let mut data = Vec::with_capacity(rows.len() * 2);
            for &row in rows {
                data.extend_from_slice(&inputs.data[row * 2..row * 2 + 2]);
            }
            Tensor::from_vec(data, vec![rows.len(), 2])
        },
        |model, next_epoch, epoch| {
            if next_epoch % 50 == 0 || next_epoch == epochs {
                println!(
                    "epoch={next_epoch:>3} accuracy={}/{} mse={:.4}",
                    epoch.correct,
                    epoch.samples,
                    epoch.loss_sum / epoch.samples as f64
                );
            }
            if profile && !epoch.layer_ns.is_empty() {
                let mut hottest = epoch.layer_ns.clone();
                hottest.sort_by_key(|(_, ns)| std::cmp::Reverse(*ns));
                println!(
                    "profile_epoch={next_epoch} hottest={:?}",
                    &hottest[..hottest.len().min(3)]
                );
            }
            if let Some(path) = checkpoint_path.as_deref() {
                let checkpoint = TrainingCheckpoint::capture(
                    model,
                    next_epoch,
                    rng_state().to_le_bytes().to_vec(),
                )?;
                checkpoint
                    .save(Path::new(path), XOR_CONFIG)
                    .map_err(|error| error.to_string())?;
            }
            Ok(())
        },
    )?;
    println!(
        "fit_done next_epoch={} epochs_completed={} budget_exhausted={} elapsed={:.3}s",
        report.next_epoch,
        report.epochs_completed,
        report.budget_exhausted,
        trainer.elapsed().as_secs_f64()
    );

    model.0.set_training(false);
    println!("\nFinal predictions:");
    for (row, &label) in labels.iter().enumerate() {
        let input = Tensor::from_vec(inputs.data[row * 2..row * 2 + 2].to_vec(), vec![2]);
        let output = model.0.forward(&input.view());
        println!(
            "  {:?} -> {:.3} (label {label})",
            input.data,
            output.data[0].to_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xor_training_checkpoint_resumes_exactly() {
        let (inputs, labels) = input_data();
        let order = [0, 1, 2, 3];
        let prepare = |rows: &[usize]| {
            let data = rows
                .iter()
                .flat_map(|&row| inputs.data[row * 2..row * 2 + 2].iter().copied())
                .collect();
            Tensor::from_vec(data, vec![rows.len(), 2])
        };

        super::trainer_conformance::assert_trainer_conformance(
            "xor-adapter",
            || XorModel(model()),
            &order,
            &labels,
            2,
            5,
            || {
                let inputs = &inputs;
                move |rows: &[usize]| {
                    Tensor::from_vec(
                        rows.iter()
                            .flat_map(|&row| inputs.data[row * 2..row * 2 + 2].iter().copied())
                            .collect(),
                        vec![rows.len(), 2],
                    )
                }
            },
            || seed_rng(SEED),
            || rng_state().to_le_bytes().to_vec(),
            |state| {
                restore_rng_state(u64::from_le_bytes(
                    state.try_into().map_err(|_| "bad RNG state".to_string())?,
                ))
                .map_err(str::to_owned)
            },
        );

        seed_rng(SEED);
        let mut uninterrupted = XorModel(model());
        let trainer = Trainer::new(2, None, true);
        trainer
            .train_epoch(&mut uninterrupted, &order, &labels, 5, &prepare)
            .unwrap();
        trainer
            .train_epoch(&mut uninterrupted, &order, &labels, 5, &prepare)
            .unwrap();
        let expected = uninterrupted.save_training_state().unwrap();

        seed_rng(SEED);
        let mut stopped = XorModel(model());
        let budget = Trainer::new(2, Some(Duration::ZERO), true);
        let mut stopped_checkpoint = None;
        let fit = budget
            .fit_epochs(
                &mut stopped,
                0,
                2,
                &order,
                &labels,
                5,
                &prepare,
                |model, next_epoch, report| {
                    assert!(!report.layer_ns.is_empty());
                    stopped_checkpoint = Some(TrainingCheckpoint::capture(
                        model,
                        next_epoch,
                        rng_state().to_le_bytes().to_vec(),
                    )?);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(fit.epochs_completed, 1);
        assert!(fit.budget_exhausted);
        let checkpoint = stopped_checkpoint.unwrap();
        let path =
            std::env::temp_dir().join(format!("integers-xor-resume-{}.bin", std::process::id()));
        checkpoint.save(&path, XOR_CONFIG).unwrap();
        let checkpoint = TrainingCheckpoint::load(&path, XOR_CONFIG).unwrap();

        seed_rng(SEED);
        let mut resumed = XorModel(model());
        checkpoint.restore(&mut resumed).unwrap();
        restore_rng_state(u64::from_le_bytes(
            checkpoint.sampler_state.as_slice().try_into().unwrap(),
        ))
        .unwrap();
        let report = trainer
            .train_epoch(&mut resumed, &order, &labels, 5, &prepare)
            .unwrap();
        assert_eq!(report.batches, 2);
        assert!(!report.layer_ns.is_empty());
        assert_eq!(resumed.save_training_state().unwrap(), expected);
        std::fs::remove_file(path).unwrap();
    }
}
