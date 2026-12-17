//! Paired rounding/scale smoke experiment on bundled Iris or training-only MNIST.
#[cfg(test)]
#[path = "../tests/support/trainer_conformance.rs"]
mod trainer_conformance;

use std::{path::PathBuf, time::Duration};

#[allow(dead_code)]
#[path = "mnist_nn/mnist_loader.rs"]
mod mnist_loader;
use integers::{
    Dyadic, Tensor,
    nn::{
        Sequential,
        research::{Affine, Gelu, Norm, Precision, Residual},
        training::{Trainer, TrainingCheckpoint},
    },
    rng::{XorShift64, restore_rng_state, rng_state, seed_rng},
};

const SEED: u64 = 4242;

fn data(tsv: &str) -> (Tensor, Vec<usize>) {
    let mut x = vec![];
    let mut y = vec![];
    for row in tsv.lines() {
        let mut cols = row.split_whitespace();
        for field in cols.by_ref().take(4) {
            // Both splits use the same fixed preprocessing: centimetres / 8.
            x.push(Dyadic::new(
                (field.parse::<f64>().unwrap() * 128.).round() as i32,
                10,
            ));
        }
        y.push(cols.next().unwrap().parse().unwrap());
    }
    (Tensor::from_vec(x, vec![y.len(), 4, 1, 1]), y)
}

type Split = (Tensor, Vec<usize>);

fn mnist(dir: &std::path::Path) -> (Split, Split) {
    let pool = mnist_loader::load_mnist_idx(
        &dir.join("train-images-idx3-ubyte"),
        &dir.join("train-labels-idx1-ubyte"),
        true,
    )
    .unwrap();
    assert_eq!(pool.inputs.shape, [60000, 784]);
    // Average each nonoverlapping 4x4 tile, preserving all fractional bits.
    let split = |range: std::ops::Range<usize>| {
        let mut x = Vec::new();
        let labels = pool.labels[range.clone()]
            .iter()
            .map(|&y| y as usize)
            .collect();
        let n = range.len();
        for i in range {
            for r in 0..7 {
                for c in 0..7 {
                    let start = i * 784 + r * 112 + c * 4;
                    let mut sum = 0;
                    for j in 0..4 {
                        for k in 0..4 {
                            sum += pool.inputs.data[start + j * 28 + k].v
                        }
                    }
                    x.push(Dyadic::new(sum, 11));
                }
            }
        }
        (Tensor::from_vec(x, vec![n, 1, 7, 7]), labels)
    };
    (split(0..512), split(512..640))
}

fn model(p: Precision, early: bool, images: bool) -> Sequential {
    let mut rng = XorShift64::new(SEED);
    let mut affine = |shape: Vec<usize>| {
        let bias = Tensor::from_vec(vec![Dyadic::new(0, 20); shape[0]], vec![shape[0]]);
        let values = (0..shape.iter().product::<usize>())
            .map(|_| Dyadic::new((rng.gen_range(129) as i32 - 64) << 13, 20))
            .collect();
        let w = Tensor::from_vec(values, shape);
        let layer = if w.shape.len() == 2 {
            Affine::linear(w, bias, p)
        } else {
            Affine::conv2d(w, bias, p)
        };
        let layer = layer.with_momentum(1, 1);
        if early {
            layer.round_products(7)
        } else {
            layer
        }
    };
    let mut net = Sequential::new();
    net.add(affine(if images {
        vec![8, 1, 3, 3]
    } else {
        vec![8, 4, 1, 1]
    }));
    net.add(Norm::batch(8));
    let mut branch = Sequential::new();
    branch.add(affine(vec![8, 8, 1, 1]));
    branch.add(Norm::batch(8));
    branch.add(Gelu::default());
    net.add(Residual::new(branch));
    net.add(affine(if images {
        vec![10, 8 * 5 * 5]
    } else {
        vec![3, 8]
    }));
    net
}

fn subset(x: &Tensor, rows: &[usize]) -> Tensor {
    let sample_size = x.data.len() / x.shape[0];
    let mut shape = x.shape.clone();
    shape[0] = rows.len();
    Tensor::from_vec(
        rows.iter()
            .flat_map(|&row| {
                x.data[row * sample_size..(row + 1) * sample_size]
                    .iter()
                    .copied()
            })
            .collect(),
        shape,
    )
}

fn fingerprint(x: &Tensor, y: &[usize], test: &Tensor, labels: &[usize]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (tensor, targets) in [(x, y), (test, labels)] {
        for value in &tensor.data {
            for byte in value
                .v
                .to_le_bytes()
                .into_iter()
                .chain(value.s.to_le_bytes())
            {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        for &label in targets {
            hash = (hash ^ label as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1);
    let images = path.is_some();
    let ((x, y), (test, labels)) = match path {
        Some(dir) => mnist(std::path::Path::new(&dir)),
        None => (
            data(include_str!("../data/iris_train.tsv")),
            data(include_str!("../data/iris_test.tsv")),
        ),
    };
    let budget = std::env::var("INTEGER_TIME_BUDGET_SECS")
        .ok()
        .map(|value| value.parse::<u64>())
        .transpose()?
        .map(Duration::from_secs);
    let profile = std::env::var("INTEGER_PROFILE").is_ok_and(|value| value != "0");
    let resume = std::env::var("INTEGER_RESUME").is_ok_and(|value| value == "1");
    let checkpoint_base = std::env::var_os("INTEGER_CHECKPOINT_PATH").map(PathBuf::from);
    if resume && checkpoint_base.is_none() {
        return Err("INTEGER_RESUME requires INTEGER_CHECKPOINT_PATH".into());
    }
    let max_steps =
        std::env::var("INTEGER_STEPS").map_or(Ok(100usize), |value| value.parse::<usize>())?;
    'candidates: for p in [Precision::Fixed(7), Precision::Adaptive(32)] {
        for early in [true, false] {
            seed_rng(SEED);
            let mut net = model(p, early, images);
            let batch = if images { 32 } else { y.len() };
            let config = format!(
                "integer-roadmap-v1|precision={p:?}|round_products={early}|images={images}|seed={SEED}|fingerprint={:016x}",
                fingerprint(&x, &y, &test, &labels)
            );
            let checkpoint_path = checkpoint_base.as_ref().map(|base| {
                let mut path = base.as_os_str().to_os_string();
                path.push(format!(".{p:?}-early{early}"));
                PathBuf::from(path)
            });
            let first_step =
                if resume && checkpoint_path.as_deref().is_some_and(|path| path.exists()) {
                    let checkpoint = TrainingCheckpoint::load(
                        checkpoint_path
                            .as_deref()
                            .ok_or("INTEGER_RESUME requires INTEGER_CHECKPOINT_PATH")?,
                        &config,
                    )?;
                    checkpoint
                        .restore(&mut net)
                        .map_err(std::io::Error::other)?;
                    restore_rng_state(u64::from_le_bytes(
                        checkpoint.sampler_state.as_slice().try_into()?,
                    ))
                    .map_err(std::io::Error::other)?;
                    checkpoint.next_epoch
                } else {
                    0
                };
            let trainer = Trainer::new(batch, budget, profile);
            let mut budget_stop = false;
            for step in first_step..max_steps {
                let start = step * batch % y.len();
                let order: Vec<_> = (0..batch)
                    .map(|offset| (start + offset) % y.len())
                    .collect();
                let report = trainer
                    .train_epoch(&mut net, &order, &y, 5, |rows| subset(&x, rows))
                    .map_err(std::io::Error::other)?;
                if profile {
                    let mut hottest = report.layer_ns.clone();
                    hottest.sort_by_key(|(_, ns)| std::cmp::Reverse(*ns));
                    println!(
                        "profile={p:?}/early={early} step={} hottest={:?}",
                        step + 1,
                        &hottest[..hottest.len().min(5)]
                    );
                }
                budget_stop = trainer.budget_expired();
                if budget_stop {
                    let saved_rng = rng_state();
                    net.set_training(false);
                    let validation = net.forward_batch(&test);
                    let correct = validation
                        .data
                        .chunks_exact(validation.shape[1])
                        .zip(&labels)
                        .filter(|(row, label)| {
                            row.iter()
                                .enumerate()
                                .max_by_key(|(_, value)| value.v)
                                .unwrap()
                                .0
                                == **label
                        })
                        .count();
                    net.set_training(true);
                    restore_rng_state(saved_rng).map_err(std::io::Error::other)?;
                    println!(
                        "budget_validation precision={p:?} round_products={early} \
                         held-out={correct}/{}",
                        labels.len()
                    );
                }
                if let Some(path) = checkpoint_path.as_deref() {
                    TrainingCheckpoint::capture(&net, step + 1, rng_state().to_le_bytes().to_vec())
                        .map_err(std::io::Error::other)?
                        .save(path, &config)?;
                }
                if budget_stop {
                    println!(
                        "budget_stop precision={p:?} round_products={early} next_step={}",
                        step + 1
                    );
                    break;
                }
            }
            net.set_training(false);
            let scores = net.forward_batch(&test);
            let correct = scores
                .data
                .chunks_exact(scores.shape[1])
                .zip(&labels)
                .filter(|(row, y)| {
                    row.iter().enumerate().max_by_key(|(_, d)| d.v).unwrap().0 == **y
                })
                .count();
            println!(
                "seed={SEED} {p:?} round_products={early} held-out={correct}/{}",
                labels.len(),
            );
            if budget_stop {
                break 'candidates;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roadmap_candidates_profile_budget_and_resume_exactly() {
        let x = Tensor::from_vec(
            [
                250, 400, 180, 90, 300, 240, 160, 80, 520, 390, 600, 210, 410, 340, 300, 130,
            ]
            .into_iter()
            .map(|v| Dyadic::new(v, 10))
            .collect(),
            vec![4, 4, 1, 1],
        );
        let y = [0, 0, 2, 1];
        for precision in [Precision::Fixed(7), Precision::Adaptive(32)] {
            for early in [true, false] {
                let order = [0, 1, 2, 3];
                super::trainer_conformance::assert_trainer_conformance(
                    &format!(
                        "roadmap-{}-{early}",
                        matches!(precision, Precision::Adaptive(_))
                    ),
                    || model(precision, early, false),
                    &order,
                    &y,
                    2,
                    5,
                    || {
                        let x = &x;
                        move |rows: &[usize]| subset(x, rows)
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
                let mut uninterrupted = model(precision, early, false);
                let unbudgeted = Trainer::new(2, None, true);
                let first = unbudgeted
                    .train_epoch(&mut uninterrupted, &[0, 1], &y, 5, |rows| subset(&x, rows))
                    .unwrap();
                assert!(!first.layer_ns.is_empty());
                let expected_rng = rng_state();
                unbudgeted
                    .train_epoch(&mut uninterrupted, &[2, 3], &y, 5, |rows| subset(&x, rows))
                    .unwrap();
                let expected_state = uninterrupted.save_training_state().unwrap();

                seed_rng(SEED);
                let mut stopped = model(precision, early, false);
                let budgeted = Trainer::new(2, Some(Duration::ZERO), true);
                budgeted
                    .train_epoch(&mut stopped, &[0, 1], &y, 5, |rows| subset(&x, rows))
                    .unwrap();
                assert!(budgeted.budget_expired());
                let checkpoint =
                    TrainingCheckpoint::capture(&stopped, 1, rng_state().to_le_bytes().to_vec())
                        .unwrap();
                let config = format!(
                    "roadmap-test|adaptive={}|early={early}",
                    matches!(precision, Precision::Adaptive(_))
                );
                let checkpoint_path = std::env::temp_dir().join(format!(
                    "integers-roadmap-resume-{}-{}-{early}.bin",
                    std::process::id(),
                    matches!(precision, Precision::Adaptive(_))
                ));
                checkpoint.save(&checkpoint_path, &config).unwrap();
                let checkpoint = TrainingCheckpoint::load(&checkpoint_path, &config).unwrap();

                seed_rng(SEED);
                let mut resumed = model(precision, early, false);
                checkpoint.restore(&mut resumed).unwrap();
                let sampler_rng =
                    u64::from_le_bytes(checkpoint.sampler_state.as_slice().try_into().unwrap());
                assert_eq!(sampler_rng, expected_rng);
                restore_rng_state(sampler_rng).unwrap();
                let resumed_trainer = Trainer::new(2, None, true);
                let next = resumed_trainer
                    .train_epoch(&mut resumed, &[2, 3], &y, 5, |rows| subset(&x, rows))
                    .unwrap();
                assert!(!next.layer_ns.is_empty());
                assert_eq!(resumed.save_training_state().unwrap(), expected_state);
                std::fs::remove_file(checkpoint_path).unwrap();
            }
        }
    }
}
