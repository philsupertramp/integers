//! Held-out, paired integer/FP32 dense MLP experiment for issue #15.
//! A validation-only run never opens test data. A final run evaluates test
//! exactly once after the fixed training budget.
//! No FP arithmetic is performed in the integer Sequential training path.

#[cfg(test)]
#[path = "../tests/support/trainer_conformance.rs"]
mod trainer_conformance;

// The shared FP32 oracle exposes training helpers used by other experiments.
// This target intentionally exercises only a subset of that reference API.
#[allow(dead_code)]
#[path = "../experiments/cnn_reference.rs"]
mod cnn_reference;
#[path = "mnist_nn/mnist_loader.rs"]
mod mnist_loader;
#[path = "../experiments/protocol.rs"]
mod protocol;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cnn_reference::Treatment;
use integers::data::Dataset;
use integers::dyadic::{Dyadic, Tensor};
use integers::nn::{Linear, ReLU, Sequential};
use integers::rng::seed_rng;
use integers::{argmax, mse_grad};

const SHIFT: u32 = 7;
const LR_SHIFT: u32 = 7;
const IRIS_LR_SHIFT: u32 = 6; // selected from validation-only 3-split HPO
const MOM_SHIFT: u32 = 1;
const GRAD_CLIP: i32 = 8192;
const OUTPUT_BITS: u32 = 31;
// Fixed independently of model seed: the same examples are held out in all runs.
const SPLIT_SEED: u64 = 0x0123_4567_89AB_CDEF;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Integer,
    Fp32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Task {
    Iris,
    Mnist,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Architecture {
    Dense,
    Cnn,
    Cnn4,
    Cnn8,
    Cnn12,
    Cnn16,
    Cnn20,
}
struct Config {
    treatment: Treatment,
    adaptive: bool,
    task: Task,
    backend: Backend,
    architecture: Architecture,
    seed: u64,
    epochs: usize,
    batch: usize,
    lr_shift: u32,
    train_limit: Option<usize>,
    validation_limit: Option<usize>,
    data_dir: PathBuf,
    prepared_data: bool,
    report: PathBuf,
    smoke: bool,
    ci_sample: bool,
    validation_only: bool,
    final_test: bool,
    profile_training: bool,
    split_seed: u64,
}
impl Config {
    fn parse() -> Self {
        let args: Vec<String> = env::args().skip(1).collect();
        let mut cfg = Self {
            treatment: Treatment::Plain,
            task: Task::Iris,
            backend: Backend::Integer,
            adaptive: false,
            architecture: Architecture::Dense,
            seed: 1337,
            epochs: 0,
            train_limit: None,
            validation_limit: None,
            batch: 32,
            lr_shift: LR_SHIFT,
            data_dir: PathBuf::from("data/mnist"),
            prepared_data: false,
            report: PathBuf::from("reports/held_out.json"),
            smoke: false,
            ci_sample: false,
            validation_only: false,
            final_test: false,
            profile_training: false,
            split_seed: SPLIT_SEED,
        };
        let mut i = 0;
        let mut explicit_lr = false;
        while i < args.len() {
            let key = &args[i];
            if key == "--smoke" {
                cfg.smoke = true;
                i += 1;
                continue;
            }
            if key == "--ci-sample" {
                cfg.ci_sample = true;
                i += 1;
                continue;
            }
            if key == "--validation-only" {
                cfg.validation_only = true;
                i += 1;
                continue;
            }
            if key == "--adaptive" {
                cfg.adaptive = true;
                i += 1;
                continue;
            }
            if key == "--prepared-data" {
                cfg.prepared_data = true;
                i += 1;
                continue;
            }
            if key == "--final-test" {
                cfg.final_test = true;
                i += 1;
                continue;
            }
            if key == "--profile-training" {
                cfg.profile_training = true;
                i += 1;
                continue;
            }
            let value = args
                .get(i + 1)
                .unwrap_or_else(|| panic!("missing value for {key}"));
            match key.as_str() {
                "--treatment" => cfg.treatment = Treatment::parse(value),
                "--dataset" => {
                    cfg.task = match value.as_str() {
                        "iris" => Task::Iris,
                        "mnist" => Task::Mnist,
                        _ => panic!("unknown dataset: {value}"),
                    }
                }
                "--architecture" => {
                    cfg.architecture = match value.as_str() {
                        "dense" => Architecture::Dense,
                        "cnn" => Architecture::Cnn,
                        "cnn4" => Architecture::Cnn4,
                        "cnn8" => Architecture::Cnn8,
                        "cnn12" => Architecture::Cnn12,
                        "cnn16" => Architecture::Cnn16,
                        "cnn20" => Architecture::Cnn20,
                        _ => panic!("unknown architecture: {value}"),
                    }
                }
                "--train-limit" => {
                    cfg.train_limit = Some(value.parse().expect("invalid training sample limit"))
                }
                "--validation-limit" => {
                    cfg.validation_limit =
                        Some(value.parse().expect("invalid validation sample limit"))
                }
                "--backend" => {
                    cfg.backend = match value.as_str() {
                        "integer" => Backend::Integer,
                        "fp32" => Backend::Fp32,
                        _ => panic!("unknown backend: {value}"),
                    }
                }
                "--seed" => cfg.seed = value.parse().expect("invalid seed"),
                "--epochs" => cfg.epochs = value.parse().expect("invalid epochs"),
                "--batch-size" => cfg.batch = value.parse().expect("invalid batch size"),
                "--lr-shift" => {
                    cfg.lr_shift = value.parse().expect("invalid lr shift");
                    explicit_lr = true;
                }
                "--split-seed" => cfg.split_seed = value.parse().expect("invalid split seed"),
                "--data-dir" => cfg.data_dir = PathBuf::from(value),
                "--report" => cfg.report = PathBuf::from(value),
                _ => panic!("unknown option: {key}"),
            }
            i += 2;
        }
        assert!(
            cfg.architecture == Architecture::Dense || cfg.task == Task::Mnist,
            "CNN requires MNIST"
        );
        assert!(
            !cfg.adaptive
                || (cfg.backend == Backend::Integer
                    && cfg.validation_only
                    && !matches!(cfg.architecture, Architecture::Dense | Architecture::Cnn))
        );
        assert!(
            cfg.treatment == Treatment::Plain
                || (cfg.validation_only
                    && (cfg.adaptive || cfg.backend == Backend::Fp32)
                    && !matches!(cfg.architecture, Architecture::Dense | Architecture::Cnn)),
            "depth treatments require --validation-only with --adaptive or --backend fp32"
        );
        assert!(
            cfg.train_limit.is_none_or(|v| v > 0) && cfg.validation_limit.is_none_or(|v| v > 0),
            "sample limits must be positive"
        );
        assert!(
            (cfg.train_limit.is_none() && cfg.validation_limit.is_none())
                || (cfg.validation_only && !cfg.ci_sample),
            "sample limits require validation-only mode"
        );
        if !explicit_lr && cfg.task == Task::Iris {
            cfg.lr_shift = IRIS_LR_SHIFT;
        }
        if cfg.epochs == 0 {
            cfg.epochs = if cfg.smoke {
                2
            } else if cfg.task == Task::Iris {
                200
            } else {
                10
            };
        }
        assert!(
            cfg.seed != 0
                && cfg.split_seed != 0
                && cfg.batch > 0
                && cfg.epochs > 0
                && cfg.lr_shift <= 30,
            "invalid seed, split seed, batch, epochs, or lr shift"
        );
        assert!(
            !cfg.profile_training
                || (cfg.architecture == Architecture::Dense && cfg.validation_only),
            "training profiling requires dense --validation-only mode"
        );
        assert!(
            !cfg.validation_only || !cfg.ci_sample,
            "--validation-only and --ci-sample are mutually exclusive"
        );
        assert!(
            !cfg.final_test || (!cfg.validation_only && !cfg.ci_sample && !cfg.smoke),
            "--final-test cannot be combined with validation-only, CI sample or smoke"
        );
        assert!(
            cfg.task != Task::Mnist || cfg.validation_only || cfg.ci_sample || cfg.final_test,
            "MNIST test access requires explicit --final-test; use --validation-only during development"
        );
        assert!(
            !cfg.ci_sample || (cfg.task == Task::Mnist && !cfg.smoke),
            "--ci-sample is only supported for MNIST and cannot be combined with --smoke"
        );
        cfg
    }
}

struct ExperimentData {
    pool: Dataset,
    test: Dataset,
    train_ids: Vec<usize>,
    validation_ids: Vec<usize>,
}

fn iris_rows(path: &Path) -> Vec<([f32; 4], u8)> {
    let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let parts: Vec<_> = line.trim().split('\t').collect();
            assert_eq!(
                parts.len(),
                5,
                "Iris TSV must have four features and a class label"
            );
            let x = std::array::from_fn(|i| parts[i].parse::<f32>().expect("invalid Iris feature"));
            let y = parts[4].parse::<u8>().expect("invalid Iris label");
            assert!(y < 3, "Iris class must be 0..2");
            (x, y)
        })
        .collect()
}

/// Normalize using training features ONLY; validation/test features never
/// influence fit statistics. Their values may naturally exceed the fit range.
fn iris_dataset(rows: &[([f32; 4], u8)], limits: &[(f32, f32); 4]) -> Dataset {
    let mut data = Vec::with_capacity(rows.len() * 4);
    let mut targets = Vec::with_capacity(rows.len() * 3);
    for (x, y) in rows {
        for j in 0..4 {
            let (lo, hi) = limits[j];
            let q = if hi > lo {
                ((x[j] - lo) / (hi - lo) * 254.0 - 127.0).round()
            } else {
                0.0
            };
            data.push(Dyadic::new(
                q.clamp(i32::MIN as f32, i32::MAX as f32) as i32,
                SHIFT,
            ));
        }
        for c in 0..3 {
            targets.push(Dyadic::new(if c == *y as usize { 127 } else { 0 }, SHIFT));
        }
    }
    Dataset {
        inputs: Tensor::from_vec(data, vec![rows.len(), 4]),
        labels: rows.iter().map(|r| r.1).collect(),
        targets: Tensor::from_vec(targets, vec![rows.len(), 3]),
        n_classes: 3,
        input_shift: SHIFT as i32,
    }
}

fn load_data(cfg: &Config) -> ExperimentData {
    match cfg.task {
        Task::Iris => {
            // Historical repository split (130 development + 20 reserved).
            // IMPORTANT: the 20 were already evaluated in historical blogs;
            // this is a held-out protocol, not a pristine never-seen dataset.
            let pool = iris_rows(Path::new("data/iris_train.tsv"));
            // HPO must not even READ the historically reused test file.
            let test = if cfg.validation_only {
                Vec::new()
            } else {
                iris_rows(Path::new("data/iris_test.tsv"))
            };
            assert_eq!(pool.len(), 130, "expected bundled Iris development split");
            if !cfg.validation_only {
                assert_eq!(test.len(), 20, "expected Iris test split");
            }
            let labels: Vec<u8> = pool.iter().map(|r| r.1).collect();
            let (mut train_ids, validation_ids) = protocol::stratified_validation(
                &labels,
                if cfg.smoke { 1 } else { 8 },
                cfg.split_seed,
            );
            if cfg.smoke {
                let mut seen = [0; 3];
                train_ids.retain(|&idx| {
                    let c = labels[idx] as usize;
                    seen[c] += 1;
                    seen[c] <= 4
                });
            }
            let limits = std::array::from_fn(|j| {
                let lo = train_ids
                    .iter()
                    .map(|&i| pool[i].0[j])
                    .fold(f32::INFINITY, f32::min);
                let hi = train_ids
                    .iter()
                    .map(|&i| pool[i].0[j])
                    .fold(f32::NEG_INFINITY, f32::max);
                (lo, hi)
            });
            ExperimentData {
                pool: iris_dataset(&pool, &limits),
                test: iris_dataset(&test, &limits),
                train_ids,
                validation_ids,
            }
        }
        Task::Mnist => {
            let (pool, test) = if cfg.prepared_data {
                mnist_loader::load_prepared_mnist(&cfg.data_dir, cfg.validation_only)
            } else if cfg.validation_only {
                // Only canonical TRAINING IDX paths are constructed here.
                // No format auto-probe, metadata lookup, file read, or
                // allocation ever touches the official 10k test partition.
                let pool = mnist_loader::load_mnist_idx(
                    &cfg.data_dir.join("train-images-idx3-ubyte"),
                    &cfg.data_dir.join("train-labels-idx1-ubyte"),
                    true,
                )
                .expect("canonical MNIST training IDX loading failed");
                let empty_test = Dataset {
                    inputs: Tensor::from_vec(Vec::new(), vec![0, 784]),
                    labels: Vec::new(),
                    targets: Tensor::from_vec(Vec::new(), vec![0, 10]),
                    n_classes: 10,
                    input_shift: SHIFT as i32,
                };
                (pool, empty_test)
            } else {
                // Historical CI sampled mode and the explicit final-test mode
                // continue to require all four files. No test evaluation
                // occurs until the final training budget is complete.
                mnist_loader::load_mnist_auto(&cfg.data_dir, true)
                    .expect("MNIST IDX/Parquet loading failed")
            };
            assert_eq!(
                pool.len(),
                60000,
                "full canonical MNIST training split required; do not benchmark subsets"
            );
            assert_eq!(
                test.len(),
                if cfg.validation_only { 0 } else { 10000 },
                "MNIST test count mismatch"
            );
            assert_eq!((pool.n_features(), pool.n_classes), (784, 10));
            let validation_per_class = if cfg.smoke {
                1
            } else if cfg.ci_sample {
                20
            } else {
                500
            };
            let (mut train_ids, validation_ids) =
                protocol::stratified_validation(&pool.labels, validation_per_class, cfg.split_seed);
            if cfg.ci_sample || cfg.smoke {
                // The CI profile samples 64 examples per class from the ENTIRE
                // remaining training pool with an independent fixed RNG stream.
                // No validation or test row can be selected for training.
                let max_per_class = if cfg.ci_sample { 64 } else { 4 };
                let mut seen = [0; 10];
                let randomized = protocol::epoch_order(&train_ids, cfg.split_seed ^ 0xC1C1_0000, 0);
                train_ids = randomized
                    .into_iter()
                    .filter(|&idx| {
                        let c = pool.labels[idx] as usize;
                        if seen[c] == max_per_class {
                            return false;
                        }
                        seen[c] += 1;
                        true
                    })
                    .collect();
                assert!(
                    seen.iter().all(|&count| count == max_per_class),
                    "insufficient per-class MNIST rows for sampled run"
                );
                train_ids.sort_unstable();
            }
            ExperimentData {
                pool,
                test,
                train_ids,
                validation_ids,
            }
        }
    }
}

struct DenseFp32 {
    input: usize,
    output: usize,
    weights: Vec<f32>,
    biases: Vec<f32>,
    grad_w: Vec<f32>,
    grad_b: Vec<f32>,
    vel_w: Vec<f32>,
    vel_b: Vec<f32>,
}
fn decoded(x: Dyadic) -> f32 {
    (x.v as f32) * 2f32.powi(-(x.s as i32))
}
impl DenseFp32 {
    fn from_integer(layer: &Linear) -> Self {
        let w: Vec<f32> = layer.weights.data.iter().copied().map(decoded).collect();
        let b: Vec<f32> = layer.biases.data.iter().copied().map(decoded).collect();
        Self {
            input: layer.in_features,
            output: layer.out_features,
            grad_w: vec![0.0; w.len()],
            grad_b: vec![0.0; b.len()],
            vel_w: vec![0.0; w.len()],
            vel_b: vec![0.0; b.len()],
            weights: w,
            biases: b,
        }
    }
    fn zero_grad(&mut self) {
        self.grad_w.fill(0.0);
        self.grad_b.fill(0.0);
    }
    fn update(&mut self, lr_shift: u32, samples: usize) {
        assert!(samples > 0, "FP32 update requires positive sample count");
        let inv_samples = 1.0f32 / samples as f32;
        // Apply the mean of summed per-example gradients BEFORE momentum.
        // Same architecture, starting weights, batch order, learning-rate and
        // momentum convention; different arithmetic (continuous FP32 vs dyadic).
        let lr = 2f32.powi(-(lr_shift as i32));
        let decay = 2f32.powi(-(MOM_SHIFT as i32));
        for i in 0..self.weights.len() {
            self.vel_w[i] = decay * self.vel_w[i] + self.grad_w[i] * inv_samples;
            self.weights[i] -= lr * self.vel_w[i];
        }
        for i in 0..self.biases.len() {
            self.vel_b[i] = decay * self.vel_b[i] + self.grad_b[i] * inv_samples;
            self.biases[i] -= lr * self.vel_b[i];
        }
    }

    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        let mut writer = integers::checkpoint::Writer::default();
        writer.u64(self.input as u64);
        writer.u64(self.output as u64);
        for values in [
            &self.weights,
            &self.biases,
            &self.grad_w,
            &self.grad_b,
            &self.vel_w,
            &self.vel_b,
        ] {
            writer.u64(values.len() as u64);
            for &value in values {
                writer.f32(value);
            }
        }
        Ok(writer.0)
    }

    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = integers::checkpoint::Reader::new(state);
        if usize::try_from(reader.u64()?).map_err(|e| e.to_string())? != self.input
            || usize::try_from(reader.u64()?).map_err(|e| e.to_string())? != self.output
        {
            return Err("FP32 dense checkpoint dimensions mismatch".into());
        }
        for values in [
            &mut self.weights,
            &mut self.biases,
            &mut self.grad_w,
            &mut self.grad_b,
            &mut self.vel_w,
            &mut self.vel_b,
        ] {
            reader.expect_len(values.len()).map_err(|e| e.to_string())?;
            for value in values {
                *value = reader.f32().map_err(|e| e.to_string())?;
            }
        }
        reader.finish().map_err(|e| e.to_string())
    }
}

struct FloatMlp {
    layers: Vec<DenseFp32>,
}
impl FloatMlp {
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        let mut writer = integers::checkpoint::Writer::default();
        writer.u64(self.layers.len() as u64);
        for layer in &self.layers {
            writer.u64(layer.input as u64);
            writer.u64(layer.output as u64);
            writer.bytes(&layer.save_training_state()?);
        }
        Ok(writer.0)
    }

    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = integers::checkpoint::Reader::new(state);
        reader
            .expect_len(self.layers.len())
            .map_err(|e| e.to_string())?;
        for layer in &mut self.layers {
            if usize::try_from(reader.u64()?).map_err(|e| e.to_string())? != layer.input
                || usize::try_from(reader.u64()?).map_err(|e| e.to_string())? != layer.output
            {
                return Err("FP32 MLP checkpoint dimensions mismatch".into());
            }
            layer.load_training_state(reader.blob().map_err(|e| e.to_string())?)?;
        }
        reader.finish().map_err(|e| e.to_string())
    }

    fn activations(&self, input: &[f32]) -> Vec<Vec<f32>> {
        let mut history = vec![input.to_vec()];
        for (k, layer) in self.layers.iter().enumerate() {
            let x = history.last().unwrap();
            assert_eq!(x.len(), layer.input);
            let mut y = layer.biases.clone();
            for (j, yj) in y.iter_mut().enumerate() {
                for (i, &xi) in x.iter().enumerate() {
                    *yj += layer.weights[j * layer.input + i] * xi;
                }
                if k + 1 < self.layers.len() {
                    *yj = yj.max(0.0);
                }
            }
            history.push(y);
        }
        history
    }
    #[allow(dead_code)] // Reference-only prediction helper, not used by the smoke example.
    fn predict(&self, input: &[f32]) -> usize {
        let values = self.activations(input);
        values
            .last()
            .unwrap()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    }
    fn zero_grad(&mut self) {
        for l in &mut self.layers {
            l.zero_grad();
        }
    }
    fn update(&mut self, lr_shift: u32, samples: usize) {
        for layer in &mut self.layers {
            layer.update(lr_shift, samples);
        }
    }
    // Shared FP32 arithmetic, split only at stopwatch boundaries.
    fn loss_and_prediction(activations: &[Vec<f32>], target: &[f32]) -> (usize, Vec<f32>) {
        let result = activations.last().unwrap();
        let pred = result
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(result.len(), target.len());
        let grad: Vec<f32> = result.iter().zip(target).map(|(p, t)| p - t).collect();
        (pred, grad)
    }

    fn backward_from_activations(&mut self, activations: &[Vec<f32>], mut grad: Vec<f32>) {
        for k in (0..self.layers.len()).rev() {
            let layer = &mut self.layers[k];
            let input_act = &activations[k];
            let mut previous = vec![0.0; layer.input];
            // Match integer Linear::backward_one: clip the per-example
            // upstream gradient before parameter accumulation.
            let clip = GRAD_CLIP as f32 / (1u32 << SHIFT) as f32;
            for (j, &grad_j) in grad.iter().enumerate().take(layer.output) {
                let g = grad_j.clamp(-clip, clip);
                layer.grad_b[j] += g;
                for i in 0..layer.input {
                    let p = j * layer.input + i;
                    layer.grad_w[p] += g * input_act[i];
                    previous[i] += g * layer.weights[p];
                }
            }
            if k > 0 {
                for (g, &a) in previous.iter_mut().zip(&activations[k]) {
                    if a <= 0.0 {
                        *g = 0.0;
                    }
                }
            }
            grad = previous;
        }
    }

    fn accumulate(&mut self, input: &[f32], target: &[f32]) -> usize {
        let activations = self.activations(input);
        let (pred, grad) = Self::loss_and_prediction(&activations, target);
        self.backward_from_activations(&activations, grad);
        pred
    }
}

fn build_models(seed: u64, dims: &[usize]) -> (Sequential, FloatMlp) {
    seed_rng(seed);
    let mut integer = Sequential::new();
    let mut float_layers = Vec::new();
    for (i, window) in dims.windows(2).enumerate() {
        let layer = Linear::new(window[0], window[1], SHIFT, SHIFT, OUTPUT_BITS)
            .with_grad_clip(GRAD_CLIP)
            .with_momentum(MOM_SHIFT);
        float_layers.push(DenseFp32::from_integer(&layer));
        integer.add(layer);
        if i + 1 < dims.len() - 1 {
            integer.add(ReLU::new());
        }
    }
    (
        integer,
        FloatMlp {
            layers: float_layers,
        },
    )
}

enum Fp32Model {
    Dense(FloatMlp),
    Cnn(cnn_reference::CnnFp32),
}
impl Fp32Model {
    fn forward_outputs(&mut self, input: &[f32]) -> Vec<f32> {
        match self {
            Self::Dense(model) => model.activations(input).pop().expect("nonempty MLP"),
            Self::Cnn(model) => model.forward(input),
        }
    }
    fn nonfinite_parameters(&self) -> usize {
        match self {
            Self::Dense(model) => model
                .layers
                .iter()
                .map(|layer| {
                    layer
                        .weights
                        .iter()
                        .chain(layer.biases.iter())
                        .chain(layer.vel_w.iter())
                        .chain(layer.vel_b.iter())
                        .filter(|x| !x.is_finite())
                        .count()
                })
                .sum(),
            Self::Cnn(model) => model.nonfinite_parameters(),
        }
    }

    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::Dense(model) => {
                let mut writer = integers::checkpoint::Writer::default();
                writer.u32(0);
                writer.bytes(&model.save_training_state()?);
                Ok(writer.0)
            }
            Self::Cnn(model) => {
                let mut writer = integers::checkpoint::Writer::default();
                writer.u32(1);
                writer.bytes(&model.save_training_state()?);
                Ok(writer.0)
            }
        }
    }

    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = integers::checkpoint::Reader::new(state);
        let tag = reader.u32().map_err(|e| e.to_string())?;
        let blob = reader.blob().map_err(|e| e.to_string())?;
        reader.finish().map_err(|e| e.to_string())?;
        match (self, tag) {
            (Self::Dense(model), 0) => model.load_training_state(blob),
            (Self::Cnn(model), 1) => model.load_training_state(blob),
            _ => Err("FP32 checkpoint backend/architecture mismatch".into()),
        }
    }
}

struct HeldOutRunner {
    integer: Sequential,
    fp32: Fp32Model,
    backend: Backend,
    treatment: Treatment,
    adaptive: bool,
    classes: usize,
}

impl integers::nn::training::TrainableModel for HeldOutRunner {
    fn train_batch(
        &mut self,
        inputs: &Tensor,
        labels: &[usize],
        learning_rate_shift: u32,
        profile_layers: bool,
    ) -> Result<integers::nn::training::BatchReport, String> {
        use integers::nn::training::BatchReport;
        if inputs.shape.first().copied() != Some(labels.len())
            || labels.is_empty()
            || labels.iter().any(|&label| label >= self.classes)
        {
            return Err("invalid held-out training batch".into());
        }
        let started = Instant::now();
        let correct = match self.backend {
            Backend::Integer => {
                self.integer.set_training(true);
                self.integer.zero_grad();
                let (correct, layers) = if profile_layers {
                    let mut forward = vec![0; self.integer.layers.len()];
                    let output = self.integer.forward_batch_timed(inputs, &mut forward);
                    let target = Tensor::from_vec(
                        labels
                            .iter()
                            .flat_map(|&label| {
                                (0..self.classes).map(move |class| {
                                    Dyadic::new(if class == label { 127 } else { 0 }, SHIFT)
                                })
                            })
                            .collect(),
                        vec![labels.len(), self.classes],
                    );
                    let mut correct = 0;
                    let gradient = if self.treatment.ce() {
                        integers::nn::research::cross_entropy(&output, labels).1
                    } else if self.adaptive {
                        integers::nn::research::mse_gradient(&output, &target)
                    } else {
                        output
                            .iter()
                            .zip(target.iter())
                            .map(|(y, t)| {
                                Tensor::from_vec(mse_grad(y.data, t.data), y.shape.to_vec())
                            })
                            .collect()
                    };
                    for (row, &label) in output.iter().zip(labels) {
                        correct += usize::from(argmax(row.data) == label);
                    }
                    let mut backward = vec![0; self.integer.layers.len()];
                    let mut update = vec![0; self.integer.layers.len()];
                    self.integer.backward_batch_timed(&gradient, &mut backward);
                    self.integer.update_timed(learning_rate_shift, &mut update);
                    let layers = self
                        .integer
                        .layers
                        .iter()
                        .enumerate()
                        .map(|(index, layer)| {
                            (
                                format!("{}[{index}]", layer.name()),
                                forward[index] + backward[index] + update[index],
                            )
                        })
                        .collect();
                    (correct, layers)
                } else {
                    let output = self.integer.forward_batch(inputs);
                    let target = Tensor::from_vec(
                        labels
                            .iter()
                            .flat_map(|&label| {
                                (0..self.classes).map(move |class| {
                                    Dyadic::new(if class == label { 127 } else { 0 }, SHIFT)
                                })
                            })
                            .collect(),
                        vec![labels.len(), self.classes],
                    );
                    let gradient = if self.treatment.ce() {
                        integers::nn::research::cross_entropy(&output, labels).1
                    } else if self.adaptive {
                        integers::nn::research::mse_gradient(&output, &target)
                    } else {
                        output
                            .iter()
                            .zip(target.iter())
                            .map(|(y, t)| {
                                Tensor::from_vec(mse_grad(y.data, t.data), y.shape.to_vec())
                            })
                            .collect()
                    };
                    let correct = output
                        .iter()
                        .zip(labels)
                        .filter(|(row, label)| argmax(row.data) == **label)
                        .count();
                    self.integer.backward_batch(&gradient);
                    self.integer.update(learning_rate_shift);
                    (correct, Vec::new())
                };
                return Ok(BatchReport {
                    correct,
                    loss_sum: 0.0,
                    layer_ns: layers,
                });
            }
            Backend::Fp32 => {
                let targets: Vec<_> = labels
                    .iter()
                    .map(|&label| {
                        let mut target = vec![0.0; self.classes];
                        target[label] = 1.0;
                        target
                    })
                    .collect();
                match &mut self.fp32 {
                    Fp32Model::Dense(model) => {
                        model.zero_grad();
                        let mut correct = 0;
                        for ((row, target), &label) in inputs
                            .data
                            .chunks_exact(inputs.data.len() / labels.len())
                            .zip(&targets)
                            .zip(labels)
                        {
                            let input: Vec<_> = row.iter().copied().map(decoded).collect();
                            if model.accumulate(&input, target) == label {
                                correct += 1;
                            }
                        }
                        model.update(learning_rate_shift, labels.len());
                        correct
                    }
                    Fp32Model::Cnn(model) => {
                        model.zero_grad();
                        let inputs: Vec<Vec<f32>> = inputs
                            .data
                            .chunks_exact(inputs.data.len() / labels.len())
                            .map(|row| row.iter().copied().map(decoded).collect())
                            .collect();
                        let predictions =
                            model.accumulate_batch(inputs, &targets, self.treatment.ce());
                        model.update(learning_rate_shift, labels.len());
                        predictions
                            .into_iter()
                            .zip(labels)
                            .filter(|(prediction, label)| prediction == *label)
                            .count()
                    }
                }
            }
        };
        Ok(BatchReport {
            correct,
            loss_sum: 0.0,
            layer_ns: if profile_layers {
                vec![("held-out::fp32".to_string(), started.elapsed().as_nanos())]
            } else {
                Vec::new()
            },
        })
    }

    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        let mut writer = integers::checkpoint::Writer::default();
        writer.bytes(&self.integer.save_training_state()?);
        writer.bytes(&self.fp32.save_training_state()?);
        Ok(writer.0)
    }

    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = integers::checkpoint::Reader::new(state);
        self.integer
            .load_training_state(reader.blob().map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        self.fp32
            .load_training_state(reader.blob().map_err(|e| e.to_string())?)?;
        reader.finish().map_err(|e| e.to_string())
    }
}

fn float_row(ds: &Dataset, i: usize) -> Vec<f32> {
    ds.get_input(i).data.iter().copied().map(decoded).collect()
}
struct Evaluation {
    correct: usize,
    predicted_counts: Vec<usize>,
    // Rows are true classes; columns are predicted classes.
    confusion: Vec<Vec<usize>>,
    nonfinite_outputs: usize,
    extreme_outputs: usize,
    max_abs_output: f64,
}
fn accuracy_integer(model: &mut Sequential, ds: &Dataset, ids: &[usize]) -> Evaluation {
    // Restart the evaluation stream on each call so validation size cannot
    // affect training draws or the rounding of a shared evaluation prefix.
    integers::rng::with_rng_seed(0x4556_414c, || evaluate_integer(model, ds, ids))
}

fn evaluate_integer(model: &mut Sequential, ds: &Dataset, ids: &[usize]) -> Evaluation {
    let mut stats = Evaluation {
        correct: 0,
        predicted_counts: vec![0; ds.n_classes],
        confusion: vec![vec![0; ds.n_classes]; ds.n_classes],
        nonfinite_outputs: 0,
        extreme_outputs: 0,
        max_abs_output: 0.0,
    };
    for &i in ids {
        let output = model.forward(&ds.get_input(i).view());
        let predicted = argmax(&output.data);
        stats.predicted_counts[predicted] += 1;
        stats.confusion[ds.labels[i] as usize][predicted] += 1;
        stats.correct += usize::from(predicted == ds.labels[i] as usize);
        for &value in &output.data {
            stats.max_abs_output = stats.max_abs_output.max(value.to_f64().abs());
            stats.extreme_outputs += usize::from(value.v == i32::MIN || value.v == i32::MAX);
        }
    }
    stats
}
#[test]
fn validation_size_does_not_change_subsequent_updates() {
    let ds = Dataset {
        inputs: Tensor::from_vec(
            (0..1568).map(|i| Dyadic::new(i % 127 - 63, 7)).collect(),
            vec![2, 784],
        ),
        labels: vec![1, 2],
        targets: Tensor::zeros(vec![2, 10]),
        n_classes: 10,
        input_shift: 7,
    };
    let train = |ids: &[usize]| {
        let (mut model, _) = cnn_reference::build_depth_variant(1337, 4, true, Treatment::Combined);
        for _ in 0..2 {
            model.set_training(false);
            accuracy_integer(&mut model, &ds, ids);
            model.set_training(true);
            model.zero_grad();
            let logits = model.forward_batch(&ds.inputs);
            let (_, g) = integers::nn::research::cross_entropy(&logits, &[1, 2]);
            model.backward_batch(&g);
            model.update(7);
        }
        let next = integers::rng::rng_next();
        // Use identical probe rounding so differing logits reflect training state.
        seed_rng(123);
        model.set_training(false);
        (model.forward_batch(&ds.inputs).data, next)
    };
    let control = train(&[]);
    assert_eq!(train(&[0]), control);
    assert_eq!(train(&[0, 1]), control);
}

fn accuracy_fp32(model: &mut Fp32Model, ds: &Dataset, ids: &[usize]) -> Evaluation {
    let mut stats = Evaluation {
        correct: 0,
        predicted_counts: vec![0; ds.n_classes],
        confusion: vec![vec![0; ds.n_classes]; ds.n_classes],
        nonfinite_outputs: 0,
        extreme_outputs: 0,
        max_abs_output: 0.0,
    };
    for &i in ids {
        let values = model.forward_outputs(&float_row(ds, i));
        let predicted = if let Fp32Model::Cnn(_) = model {
            cnn_reference::predict_class(&values)
        } else {
            // Preserve the previously measured dense reference convention.
            values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        stats.predicted_counts[predicted] += 1;
        stats.confusion[ds.labels[i] as usize][predicted] += 1;
        stats.correct += usize::from(predicted == ds.labels[i] as usize);
        for &value in &values {
            if value.is_finite() {
                stats.max_abs_output = stats.max_abs_output.max(value.abs() as f64);
            } else {
                stats.nonfinite_outputs += 1;
            }
        }
    }
    stats
}
fn fp32_parameter_nonfinite(model: &Fp32Model) -> usize {
    model.nonfinite_parameters()
}

fn peak_rss_kb() -> Option<u64> {
    // Linux ru_maxrss is process-local. On non-Linux, do not invent values.
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|s| s.split_whitespace().next()?.parse().ok())
}
fn pct(correct: usize, size: usize) -> f64 {
    100.0 * correct as f64 / size as f64
}

fn held_out_fingerprint(data: &ExperimentData, cfg: &Config) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (tensor, labels) in [
        (&data.pool.inputs, data.pool.labels.as_slice()),
        (&data.test.inputs, data.test.labels.as_slice()),
    ] {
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
        for &label in labels {
            hash = (hash ^ u64::from(label)).wrapping_mul(0x100_0000_01b3);
        }
    }
    for &index in data.train_ids.iter().chain(&data.validation_ids) {
        hash = (hash ^ index as u64).wrapping_mul(0x100_0000_01b3);
    }
    hash ^ cfg.seed ^ cfg.split_seed
}

struct Epoch {
    epoch: usize,
    train_accuracy: f64,
    validation_accuracy: f64,
    training_samples: usize,
    elapsed_ms: u128,
    training_ms: u128,
    training_profile_json: String,
    validation_ms: u128,
    validation_predictions: Vec<usize>,
    validation_confusion: Vec<Vec<usize>>,
    validation_per_class_recall_json: String,
    validation_nonfinite: usize,
    validation_extremes: usize,
    validation_max_abs: f64,
    nonfinite_fp32_params: Option<usize>,
}
#[test]
fn held_out_adapters_profile_budget_and_resume_integer_and_fp32() {
    use integers::nn::training::{TrainableModel, Trainer, TrainingCheckpoint};
    use std::time::Duration;

    let inputs = Tensor::from_vec(
        [3, -1, 2, 4, 0, 5, -2, 1, 4, 3, 0, -1, -3, 2, 5, 1]
            .into_iter()
            .map(|value| Dyadic::new(value, SHIFT))
            .collect(),
        vec![4, 4],
    );
    let labels = [0usize, 1, 2, 1];
    let run_epoch = |model: &mut HeldOutRunner, order: &[usize]| {
        Trainer::new(2, None, true)
            .train_epoch(model, order, &labels, LR_SHIFT, |rows| {
                Tensor::from_vec(
                    rows.iter()
                        .flat_map(|&row| inputs.data[row * 4..(row + 1) * 4].iter().copied())
                        .collect(),
                    vec![rows.len(), 4],
                )
            })
            .unwrap()
    };

    for (backend_name, backend) in [("integer", Backend::Integer), ("fp32", Backend::Fp32)] {
        let make = || {
            let (integer, dense) = build_models(9917, &[4, 4, 3]);
            HeldOutRunner {
                integer,
                fp32: Fp32Model::Dense(dense),
                backend,
                treatment: Treatment::Plain,
                adaptive: false,
                classes: 3,
            }
        };
        let order = [0, 1, 2, 3];
        trainer_conformance::assert_trainer_conformance(
            &format!("heldout-dense-{backend_name}"),
            make,
            &order,
            &labels,
            2,
            LR_SHIFT,
            || {
                let inputs = &inputs;
                move |rows: &[usize]| {
                    Tensor::from_vec(
                        rows.iter()
                            .flat_map(|&row| inputs.data[row * 4..row * 4 + 4].iter().copied())
                            .collect(),
                        vec![rows.len(), 4],
                    )
                }
            },
            || seed_rng(9917),
            || integers::rng::rng_state().to_le_bytes().to_vec(),
            |state| {
                integers::rng::restore_rng_state(u64::from_le_bytes(
                    state.try_into().map_err(|_| "bad RNG state".to_string())?,
                ))
                .map_err(str::to_owned)
            },
        );
        seed_rng(9917);
        let mut uninterrupted = make();
        let first = run_epoch(&mut uninterrupted, &[0, 1, 2, 3]);
        assert_eq!(first.batches, 2);
        assert!(!first.layer_ns.is_empty());
        let checkpoint = TrainingCheckpoint::capture(
            &uninterrupted,
            1,
            integers::rng::rng_state().to_le_bytes().to_vec(),
        )
        .unwrap();
        run_epoch(&mut uninterrupted, &[3, 2, 1, 0]);
        let expected = uninterrupted.save_training_state().unwrap();

        seed_rng(9917);
        let mut stopped = make();
        let budget = Trainer::new(2, Some(Duration::ZERO), true);
        budget
            .train_epoch(&mut stopped, &[0, 1, 2, 3], &labels, LR_SHIFT, |rows| {
                Tensor::from_vec(
                    rows.iter()
                        .flat_map(|&row| inputs.data[row * 4..(row + 1) * 4].iter().copied())
                        .collect(),
                    vec![rows.len(), 4],
                )
            })
            .unwrap();
        assert!(budget.budget_expired());
        let stopped_checkpoint = TrainingCheckpoint::capture(
            &stopped,
            1,
            integers::rng::rng_state().to_le_bytes().to_vec(),
        )
        .unwrap();
        let checkpoint_config = format!("held-out-dense-test|backend={backend_name}");
        let checkpoint_path = std::env::temp_dir().join(format!(
            "integers-heldout-dense-{}-{backend_name}.bin",
            std::process::id()
        ));
        stopped_checkpoint
            .save(&checkpoint_path, &checkpoint_config)
            .unwrap();
        let stopped_checkpoint =
            TrainingCheckpoint::load(&checkpoint_path, &checkpoint_config).unwrap();

        seed_rng(9917);
        let mut resumed = make();
        stopped_checkpoint.restore(&mut resumed).unwrap();
        integers::rng::restore_rng_state(u64::from_le_bytes(
            stopped_checkpoint
                .sampler_state
                .as_slice()
                .try_into()
                .unwrap(),
        ))
        .unwrap();
        let second = run_epoch(&mut resumed, &[3, 2, 1, 0]);
        assert!(!second.layer_ns.is_empty());
        assert_eq!(resumed.save_training_state().unwrap(), expected);
        assert_eq!(checkpoint.next_epoch, 1);
        std::fs::remove_file(checkpoint_path).unwrap();
    }

    // Exercise the held-out CNN reference adapter (the dense pair above also
    // exercises the native Sequential and dense FP32 state codecs).
    let cnn_inputs = Tensor::from_vec(
        (0..2 * 784)
            .map(|index| Dyadic::new((index as i32 % 31) - 15, SHIFT))
            .collect(),
        vec![2, 784],
    );
    let cnn_labels = [1usize, 2];
    let make_cnn = || {
        let (integer, reference) = cnn_reference::build_models(781);
        HeldOutRunner {
            integer,
            fp32: Fp32Model::Cnn(reference),
            backend: Backend::Fp32,
            treatment: Treatment::Plain,
            adaptive: false,
            classes: 10,
        }
    };
    trainer_conformance::assert_trainer_conformance(
        "heldout-classic-cnn-fp32",
        make_cnn,
        &[0, 1],
        &cnn_labels,
        2,
        LR_SHIFT,
        || {
            let inputs = &cnn_inputs;
            move |rows: &[usize]| {
                Tensor::from_vec(
                    rows.iter()
                        .flat_map(|&row| inputs.data[row * 784..(row + 1) * 784].iter().copied())
                        .collect(),
                    vec![rows.len(), 784],
                )
            }
        },
        || seed_rng(781),
        || integers::rng::rng_state().to_le_bytes().to_vec(),
        |state| {
            integers::rng::restore_rng_state(u64::from_le_bytes(
                state.try_into().map_err(|_| "bad RNG state".to_string())?,
            ))
            .map_err(str::to_owned)
        },
    );
    let run_cnn_epoch = |model: &mut HeldOutRunner, order: &[usize]| {
        Trainer::new(2, None, true)
            .train_epoch(model, order, &cnn_labels, LR_SHIFT, |rows| {
                Tensor::from_vec(
                    rows.iter()
                        .flat_map(|&row| {
                            cnn_inputs.data[row * 784..(row + 1) * 784].iter().copied()
                        })
                        .collect(),
                    vec![rows.len(), 784],
                )
            })
            .unwrap()
    };
    seed_rng(781);
    let mut cnn_full = make_cnn();
    assert!(!run_cnn_epoch(&mut cnn_full, &[0, 1]).layer_ns.is_empty());
    let cnn_checkpoint = TrainingCheckpoint::capture(
        &cnn_full,
        1,
        integers::rng::rng_state().to_le_bytes().to_vec(),
    )
    .unwrap();
    run_cnn_epoch(&mut cnn_full, &[1, 0]);
    let cnn_expected = cnn_full.save_training_state().unwrap();

    seed_rng(781);
    let mut cnn_stopped = make_cnn();
    let cnn_budget = Trainer::new(2, Some(Duration::ZERO), true);
    cnn_budget
        .train_epoch(&mut cnn_stopped, &[0, 1], &cnn_labels, LR_SHIFT, |rows| {
            Tensor::from_vec(
                rows.iter()
                    .flat_map(|&row| cnn_inputs.data[row * 784..(row + 1) * 784].iter().copied())
                    .collect(),
                vec![rows.len(), 784],
            )
        })
        .unwrap();
    assert!(cnn_budget.budget_expired());
    let cnn_stopped_checkpoint = TrainingCheckpoint::capture(
        &cnn_stopped,
        1,
        integers::rng::rng_state().to_le_bytes().to_vec(),
    )
    .unwrap();
    let cnn_checkpoint_path =
        std::env::temp_dir().join(format!("integers-heldout-cnn-{}.bin", std::process::id()));
    cnn_stopped_checkpoint
        .save(&cnn_checkpoint_path, "held-out-classic-cnn-test")
        .unwrap();
    let cnn_stopped_checkpoint =
        TrainingCheckpoint::load(&cnn_checkpoint_path, "held-out-classic-cnn-test").unwrap();
    seed_rng(781);
    let mut cnn_resumed = make_cnn();
    cnn_stopped_checkpoint.restore(&mut cnn_resumed).unwrap();
    integers::rng::restore_rng_state(u64::from_le_bytes(
        cnn_stopped_checkpoint
            .sampler_state
            .as_slice()
            .try_into()
            .unwrap(),
    ))
    .unwrap();
    assert!(!run_cnn_epoch(&mut cnn_resumed, &[1, 0]).layer_ns.is_empty());
    assert_eq!(cnn_resumed.save_training_state().unwrap(), cnn_expected);
    assert_eq!(cnn_checkpoint.next_epoch, 1);
    std::fs::remove_file(cnn_checkpoint_path).unwrap();

    let make_integer_cnn = || {
        let (integer, reference) = cnn_reference::build_depth_models(782, 4, false);
        HeldOutRunner {
            integer,
            fp32: Fp32Model::Cnn(reference),
            backend: Backend::Integer,
            treatment: Treatment::Plain,
            adaptive: false,
            classes: 10,
        }
    };
    seed_rng(782);
    let mut integer_cnn_full = make_integer_cnn();
    assert!(
        !run_cnn_epoch(&mut integer_cnn_full, &[0, 1])
            .layer_ns
            .is_empty()
    );
    let integer_cnn_checkpoint = TrainingCheckpoint::capture(
        &integer_cnn_full,
        1,
        integers::rng::rng_state().to_le_bytes().to_vec(),
    )
    .unwrap();
    run_cnn_epoch(&mut integer_cnn_full, &[1, 0]);
    let integer_cnn_expected = integer_cnn_full.save_training_state().unwrap();
    seed_rng(782);
    let mut integer_cnn_stopped = make_integer_cnn();
    let integer_cnn_budget = Trainer::new(2, Some(Duration::ZERO), true);
    integer_cnn_budget
        .train_epoch(
            &mut integer_cnn_stopped,
            &[0, 1],
            &cnn_labels,
            LR_SHIFT,
            |rows| {
                Tensor::from_vec(
                    rows.iter()
                        .flat_map(|&row| {
                            cnn_inputs.data[row * 784..(row + 1) * 784].iter().copied()
                        })
                        .collect(),
                    vec![rows.len(), 784],
                )
            },
        )
        .unwrap();
    assert!(integer_cnn_budget.budget_expired());
    let integer_cnn_stopped_checkpoint = TrainingCheckpoint::capture(
        &integer_cnn_stopped,
        1,
        integers::rng::rng_state().to_le_bytes().to_vec(),
    )
    .unwrap();
    seed_rng(782);
    let mut integer_cnn_resumed = make_integer_cnn();
    integer_cnn_stopped_checkpoint
        .restore(&mut integer_cnn_resumed)
        .unwrap();
    integers::rng::restore_rng_state(u64::from_le_bytes(
        integer_cnn_stopped_checkpoint
            .sampler_state
            .as_slice()
            .try_into()
            .unwrap(),
    ))
    .unwrap();
    assert!(
        !run_cnn_epoch(&mut integer_cnn_resumed, &[1, 0])
            .layer_ns
            .is_empty()
    );
    assert_eq!(
        integer_cnn_resumed.save_training_state().unwrap(),
        integer_cnn_expected
    );
    assert_eq!(integer_cnn_checkpoint.next_epoch, 1);
}

#[test]
fn held_out_depth_architecture_backend_matrix_profiles_budgets_and_resumes() {
    use integers::nn::training::{TrainableModel, Trainer, TrainingCheckpoint};
    use std::time::Duration;

    let input = Tensor::from_vec(
        (0..2 * 784)
            .map(|index| Dyadic::new((index as i32 % 29) - 14, SHIFT))
            .collect(),
        vec![2, 784],
    );
    let labels = [1usize, 2];
    let prepare = |rows: &[usize]| {
        Tensor::from_vec(
            rows.iter()
                .flat_map(|&row| input.data[row * 784..(row + 1) * 784].iter().copied())
                .collect(),
            vec![rows.len(), 784],
        )
    };

    let mut scenarios = vec![
        (
            "classic-cnn",
            None,
            "integer",
            Backend::Integer,
            false,
            Treatment::Plain,
        ),
        (
            "classic-cnn",
            None,
            "fp32",
            Backend::Fp32,
            false,
            Treatment::Plain,
        ),
    ];
    for depth in [4, 8, 12, 16, 20] {
        scenarios.extend([
            (
                "depth-cnn",
                Some(depth),
                "integer",
                Backend::Integer,
                false,
                Treatment::Plain,
            ),
            (
                "depth-cnn",
                Some(depth),
                "adaptive",
                Backend::Integer,
                true,
                Treatment::Plain,
            ),
            (
                "depth-cnn",
                Some(depth),
                "fp32",
                Backend::Fp32,
                false,
                Treatment::Plain,
            ),
        ]);
    }
    for depth in [4, 8, 12, 16, 20] {
        for treatment in [
            Treatment::BatchNorm,
            Treatment::Residual,
            Treatment::CrossEntropy,
            Treatment::Combined,
        ] {
            scenarios.extend([
                (
                    "depth-cnn-treatment",
                    Some(depth),
                    "adaptive",
                    Backend::Integer,
                    true,
                    treatment,
                ),
                (
                    "depth-cnn-treatment",
                    Some(depth),
                    "fp32",
                    Backend::Fp32,
                    true,
                    treatment,
                ),
            ]);
        }
    }
    for (case_index, (architecture, depth, backend_name, backend, adaptive, treatment)) in
        scenarios.into_iter().enumerate()
    {
        let treatment_seed = match treatment {
            Treatment::Plain => 0,
            Treatment::BatchNorm => 1,
            Treatment::Residual => 2,
            Treatment::CrossEntropy => 3,
            Treatment::Combined => 4,
        };
        let seed = 0xD000
            + depth.unwrap_or(2) as u64 * 100
            + treatment_seed * 10
            + match backend_name {
                "integer" => 0,
                "adaptive" => 1,
                _ => 2,
            };
        let make = || {
            let (integer, reference) = if let Some(depth) = depth {
                cnn_reference::build_depth_variant(seed, depth, adaptive, treatment)
            } else {
                cnn_reference::build_models(seed)
            };
            HeldOutRunner {
                integer,
                fp32: Fp32Model::Cnn(reference),
                backend,
                treatment,
                adaptive,
                classes: 10,
            }
        };
        let train_epoch = |model: &mut HeldOutRunner, order: &[usize]| {
            Trainer::new(2, None, true)
                .train_epoch(model, order, &labels, LR_SHIFT, &prepare)
                .unwrap()
        };
        let conformance_case =
            format!("{architecture}-depth-{depth:?}-{backend_name}-treatment-{treatment_seed}");
        trainer_conformance::assert_trainer_conformance(
            &conformance_case,
            make,
            &[0, 1],
            &labels,
            2,
            LR_SHIFT,
            || {
                let prepare = &prepare;
                move |rows: &[usize]| prepare(rows)
            },
            || seed_rng(seed),
            || integers::rng::rng_state().to_le_bytes().to_vec(),
            |state| {
                integers::rng::restore_rng_state(u64::from_le_bytes(
                    state.try_into().map_err(|_| "bad RNG state".to_string())?,
                ))
                .map_err(str::to_owned)
            },
        );
        seed_rng(seed);
        let mut uninterrupted = make();
        let first = train_epoch(&mut uninterrupted, &[0, 1]);
        assert!(
            !first.layer_ns.is_empty(),
            "architecture={architecture} depth={depth:?} backend={backend_name}: missing profile"
        );
        let checkpoint = TrainingCheckpoint::capture(
            &uninterrupted,
            1,
            integers::rng::rng_state().to_le_bytes().to_vec(),
        )
        .unwrap();
        train_epoch(&mut uninterrupted, &[1, 0]);
        let expected = uninterrupted.save_training_state().unwrap();

        seed_rng(seed);
        let mut stopped = make();
        let budget = Trainer::new(2, Some(Duration::ZERO), true);
        let stopped_report = budget
            .train_epoch(&mut stopped, &[0, 1], &labels, LR_SHIFT, &prepare)
            .unwrap();
        assert!(!stopped_report.layer_ns.is_empty());
        assert!(budget.budget_expired());
        let stopped_checkpoint = TrainingCheckpoint::capture(
            &stopped,
            1,
            integers::rng::rng_state().to_le_bytes().to_vec(),
        )
        .unwrap();
        let checkpoint_config = format!(
            "{architecture}|depth={depth:?}|backend={backend_name}|treatment={treatment_seed}|adaptive={adaptive}"
        );
        let checkpoint_path = std::env::temp_dir().join(format!(
            "integers-heldout-resume-{}-{case_index}.bin",
            std::process::id()
        ));
        stopped_checkpoint
            .save(&checkpoint_path, &checkpoint_config)
            .unwrap();
        let stopped_checkpoint =
            TrainingCheckpoint::load(&checkpoint_path, &checkpoint_config).unwrap();

        seed_rng(seed);
        let mut resumed = make();
        stopped_checkpoint.restore(&mut resumed).unwrap();
        integers::rng::restore_rng_state(u64::from_le_bytes(
            stopped_checkpoint
                .sampler_state
                .as_slice()
                .try_into()
                .unwrap(),
        ))
        .unwrap();
        let resumed_report = train_epoch(&mut resumed, &[1, 0]);
        assert!(!resumed_report.layer_ns.is_empty());
        assert_eq!(
            resumed.save_training_state().unwrap(),
            expected,
            "architecture={architecture} depth={depth:?} backend={backend_name}: resumed state differs"
        );
        assert_eq!(checkpoint.next_epoch, 1);
        std::fs::remove_file(checkpoint_path).unwrap();
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let load_start = Instant::now();
    let cfg = Config::parse();
    let mut data = load_data(&cfg);
    // Validation-only subsampling is performed *after* the canonical stratified
    // split, with its own deterministic selection schedule. Never touch test.
    if let Some(n) = cfg.train_limit {
        data.train_ids = protocol::epoch_order(&data.train_ids, cfg.split_seed ^ 0xC035, 0)
            .into_iter()
            .take(n)
            .collect();
    }
    if let Some(n) = cfg.validation_limit {
        data.validation_ids =
            protocol::epoch_order(&data.validation_ids, cfg.split_seed ^ 0xCAFE, 0)
                .into_iter()
                .take(n)
                .collect();
    }
    let dataset_loading_ms = load_start.elapsed().as_millis();
    let model_start = Instant::now();
    let dims = match (cfg.task, cfg.architecture) {
        (Task::Iris, _) => vec![4, 8, 8, 3],
        (Task::Mnist, Architecture::Dense) => vec![784, 128, 128, 10],
        (Task::Mnist, Architecture::Cnn) => vec![784, 2704, 676, 968, 200, 64, 10],
        (
            Task::Mnist,
            Architecture::Cnn4
            | Architecture::Cnn8
            | Architecture::Cnn12
            | Architecture::Cnn16
            | Architecture::Cnn20,
        ) => vec![784, 200, 64, 10],
    };
    let (integer, fp32) = match cfg.architecture {
        Architecture::Dense => {
            let (model, reference) = build_models(cfg.seed, &dims);
            (model, Fp32Model::Dense(reference))
        }
        Architecture::Cnn => {
            let (model, reference) = cnn_reference::build_models(cfg.seed);
            (model, Fp32Model::Cnn(reference))
        }
        Architecture::Cnn4
        | Architecture::Cnn8
        | Architecture::Cnn12
        | Architecture::Cnn16
        | Architecture::Cnn20 => {
            let depth = match cfg.architecture {
                Architecture::Cnn4 => 4,
                Architecture::Cnn8 => 8,
                Architecture::Cnn12 => 12,
                Architecture::Cnn16 => 16,
                Architecture::Cnn20 => 20,
                _ => unreachable!("only experimental CNN depths reach this branch"),
            };
            let (model, reference) = if cfg.treatment == Treatment::Plain {
                cnn_reference::build_depth_models(cfg.seed, depth, cfg.adaptive)
            } else {
                cnn_reference::build_depth_variant(cfg.seed, depth, true, cfg.treatment)
            };
            (model, Fp32Model::Cnn(reference))
        }
    };
    let model_initialization_ms = model_start.elapsed().as_millis();
    let mut runner = HeldOutRunner {
        integer,
        fp32,
        backend: cfg.backend,
        treatment: cfg.treatment,
        adaptive: cfg.adaptive,
        classes: data.pool.n_classes,
    };
    let budget = env::var("INTEGER_TIME_BUDGET_SECS")
        .ok()
        .map(|value| {
            value
                .parse::<u64>()
                .expect("invalid INTEGER_TIME_BUDGET_SECS")
        })
        .map(std::time::Duration::from_secs);
    let checkpoint_path = env::var_os("INTEGER_CHECKPOINT_PATH").map(PathBuf::from);
    let resume = env::var("INTEGER_RESUME").is_ok_and(|value| value == "1");
    let task_key = if cfg.task == Task::Iris {
        "iris"
    } else {
        "mnist"
    };
    let checkpoint_config = format!(
        "held-out-v1|dataset={task_key}|backend={:?}|architecture={:?}|treatment={:?}|adaptive={}|seed={}|split_seed={}|epochs={}|batch={}|lr={}|train_limit={:?}|validation_limit={:?}|fingerprint={:016x}",
        cfg.backend,
        cfg.architecture,
        cfg.treatment,
        cfg.adaptive,
        cfg.seed,
        cfg.split_seed,
        cfg.epochs,
        cfg.batch,
        cfg.lr_shift,
        cfg.train_limit,
        cfg.validation_limit,
        held_out_fingerprint(&data, &cfg)
    );
    let first_epoch = if resume {
        let checkpoint = integers::nn::training::TrainingCheckpoint::load(
            checkpoint_path
                .as_deref()
                .ok_or("INTEGER_RESUME=1 requires INTEGER_CHECKPOINT_PATH")?,
            &checkpoint_config,
        )?;
        checkpoint
            .restore(&mut runner)
            .map_err(std::io::Error::other)?;
        integers::rng::restore_rng_state(u64::from_le_bytes(
            checkpoint.sampler_state.as_slice().try_into()?,
        ))
        .map_err(std::io::Error::other)?;
        checkpoint.next_epoch
    } else {
        0
    };
    let labels: Vec<_> = data
        .pool
        .labels
        .iter()
        .map(|&label| usize::from(label))
        .collect();
    let trainer = integers::nn::training::Trainer::new(cfg.batch, budget, cfg.profile_training);
    let mut curve = Vec::new();
    let start = Instant::now();
    let mut budget_stopped = false;
    for epoch in first_epoch..cfg.epochs {
        let epoch_start = Instant::now();
        let order = protocol::epoch_order(&data.train_ids, cfg.seed, epoch);
        let report = trainer
            .train_epoch(&mut runner, &order, &labels, cfg.lr_shift, |ids| {
                data.pool.minibatch(ids).0
            })
            .map_err(std::io::Error::other)?;
        let correct = report.correct;
        let training_wall_ns = epoch_start.elapsed().as_nanos();
        let training_ms = training_wall_ns / 1_000_000;
        let training_profile_json = if cfg.profile_training {
            let layers = report
                .layer_ns
                .iter()
                .map(|(name, ns)| format!("{{\"name\":\"{name}\",\"elapsed_ns\":{ns}}}"))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{{\"schema\":2,\"clock\":\"Instant\",\"unit\":\"ns\",\"batches\":{},\"samples\":{},\"training_wall_ns\":{},\"input_prepare_ns\":{},\"model_train_ns\":{},\"layer_totals_inclusive\":true,\"layers\":[{}]}}",
                report.batches,
                report.samples,
                training_wall_ns,
                report.input_ns,
                report.train_ns,
                layers
            )
        } else {
            "null".to_string()
        };
        let validation_start = Instant::now();
        let val = match cfg.backend {
            Backend::Integer => {
                accuracy_integer(&mut runner.integer, &data.pool, &data.validation_ids)
            }
            Backend::Fp32 => accuracy_fp32(&mut runner.fp32, &data.pool, &data.validation_ids),
        };
        let validation_ms = validation_start.elapsed().as_millis();
        let recall_json = format!(
            "[{}]",
            val.confusion
                .iter()
                .enumerate()
                .map(|(class, row)| {
                    let total: usize = row.iter().sum();
                    if total == 0 {
                        "null".to_string()
                    } else {
                        format!("{:.8}", row[class] as f64 / total as f64)
                    }
                })
                .collect::<Vec<_>>()
                .join(",")
        );
        let metric = Epoch {
            epoch: epoch + 1,
            train_accuracy: pct(correct, data.train_ids.len()),
            validation_accuracy: pct(val.correct, data.validation_ids.len()),
            training_samples: order.len(),
            elapsed_ms: epoch_start.elapsed().as_millis(),
            training_ms,
            training_profile_json,
            validation_ms,
            validation_predictions: val.predicted_counts,
            validation_confusion: val.confusion,
            validation_per_class_recall_json: recall_json,
            validation_nonfinite: val.nonfinite_outputs,
            validation_extremes: val.extreme_outputs,
            validation_max_abs: val.max_abs_output,
            nonfinite_fp32_params: if cfg.backend == Backend::Fp32 {
                Some(fp32_parameter_nonfinite(&runner.fp32))
            } else {
                None
            },
        };
        println!(
            "epoch={} train={:.2}% val={:.2}% wall_ms={} training_ms={} validation_ms={} predictions={:?} nonfinite_outputs={} extreme_outputs={} nonfinite_fp32_parameters={:?}",
            metric.epoch,
            metric.train_accuracy,
            metric.validation_accuracy,
            metric.elapsed_ms,
            metric.training_ms,
            metric.validation_ms,
            metric.validation_predictions,
            metric.validation_nonfinite,
            metric.validation_extremes,
            metric.nonfinite_fp32_params
        );
        if cfg.profile_training {
            println!(
                "TRAINING_PROFILE epoch={} backend={} {}",
                metric.epoch,
                if cfg.backend == Backend::Integer {
                    "integer"
                } else {
                    "fp32"
                },
                metric.training_profile_json
            );
        }
        curve.push(metric);
        if let Some(path) = checkpoint_path.as_deref() {
            integers::nn::training::TrainingCheckpoint::capture(
                &runner,
                epoch + 1,
                integers::rng::rng_state().to_le_bytes().to_vec(),
            )
            .map_err(std::io::Error::other)?
            .save(path, &checkpoint_config)?;
        }
        if trainer.budget_expired() {
            println!("budget_stop next_epoch={}", epoch + 1);
            budget_stopped = epoch + 1 < cfg.epochs;
            break;
        }
    }
    // Validation-only Iris/MNIST never reads or evaluates test data.
    // CI sample MNIST never evaluates the official test data. Full runs evaluate it
    // exactly once, after the fixed epoch budget has completed.
    let evaluation_start = Instant::now();
    let test_correct = if cfg.ci_sample || cfg.validation_only || budget_stopped {
        None
    } else {
        let test_ids: Vec<usize> = (0..data.test.len()).collect();
        Some(match cfg.backend {
            Backend::Integer => {
                accuracy_integer(&mut runner.integer, &data.test, &test_ids).correct
            }
            Backend::Fp32 => accuracy_fp32(&mut runner.fp32, &data.test, &test_ids).correct,
        })
    };
    let test_evaluation_ms = evaluation_start.elapsed().as_millis();
    let total_ms = start.elapsed().as_millis();
    let (backend, scaling_policy, output_bits) = if cfg.adaptive {
        (
            "adaptive",
            "adaptive_per_tensor",
            cnn_reference::ADAPTIVE_BITS,
        )
    } else if cfg.backend == Backend::Integer {
        ("integer", "fixed", OUTPUT_BITS)
    } else {
        ("fp32", "fp32", 32)
    };
    let task = if cfg.task == Task::Iris {
        "iris"
    } else {
        "mnist"
    };
    let architecture_kind = match cfg.architecture {
        Architecture::Dense => "dense_mlp",
        Architecture::Cnn => "mnist_cnn_v1",
        Architecture::Cnn4 => "mnist_cnn_4conv_he_v2",
        Architecture::Cnn8 => "mnist_cnn_8conv_he_v2",
        Architecture::Cnn12 => "mnist_cnn_12conv_he_v2",
        Architecture::Cnn16 => "mnist_cnn_16conv_he_v2",
        Architecture::Cnn20 => "mnist_cnn_20conv_he_v2",
    };
    let architecture_kind = match cfg.treatment {
        Treatment::Plain => architecture_kind.to_string(),
        Treatment::BatchNorm => format!("{architecture_kind}_bn"),
        Treatment::Residual => format!("{architecture_kind}_residual"),
        Treatment::CrossEntropy => format!("{architecture_kind}_ce"),
        Treatment::Combined => format!("{architecture_kind}_combined"),
    };
    if let Some(correct) = test_correct {
        println!(
            "FINAL {task} {backend} seed={} test={}/{} ({:.2}%) duration_ms={total_ms}",
            cfg.seed,
            correct,
            data.test.len(),
            pct(correct, data.test.len())
        );
    } else {
        println!(
            "VALIDATION ONLY {task} {backend} seed={} test=NOT_EVALUATED duration_ms={total_ms}",
            cfg.seed
        );
    }

    let epochs: Vec<String> = curve.iter().map(|m| format!(
        "{{\"epoch\":{},\"train_accuracy_pct\":{:.6},\"validation_accuracy_pct\":{:.6},\"training_samples\":{},\"wall_ms\":{},\"training_ms\":{},\"training_profile\":{},\"validation_ms\":{},\"validation_predictions\":{:?},\"validation_confusion\":{:?},\"validation_per_class_recall\":{},\"nonfinite_outputs\":{},\"extreme_outputs\":{},\"max_abs_output\":{:.8},\"nonfinite_fp32_parameters\":{}}}",
        m.epoch, m.train_accuracy, m.validation_accuracy, m.training_samples, m.elapsed_ms, m.training_ms, m.training_profile_json, m.validation_ms,
        m.validation_predictions, m.validation_confusion, m.validation_per_class_recall_json, m.validation_nonfinite, m.validation_extremes, m.validation_max_abs,
        m.nonfinite_fp32_params.map_or("null".to_string(), |n| n.to_string()),
    )).collect();
    let rss = peak_rss_kb().map_or("null".to_owned(), |n| n.to_string());
    let test_correct_json = test_correct.map_or("null".to_owned(), |n| n.to_string());
    let test_accuracy_json = test_correct.map_or("null".to_owned(), |n| {
        format!("{:.6}", pct(n, data.test.len()))
    });
    let payload = format!(
        "{{\n  \"schema\": 1, \"dataset\": \"{task}\", \"backend\": \"{backend}\", \"smoke\": {}, \"ci_sample\": {},\n  \"seed\": {}, \"split_seed\": {}, \"epochs\": {}, \"batch_size\": {}, \"architecture_kind\": {:?}, \"train_limit\": {}, \"validation_limit\": {},\n  \"architecture\": {:?}, \"quantization_shift\": {SHIFT}, \"initialization_shift\": {SHIFT}, \"scaling_policy\": \"{scaling_policy}\", \"output_bits\": {output_bits}, \"lr_shift\": {}, \"momentum_shift\": {}, \"grad_clip_mantissa\": {},\n  \"train_size\": {}, \"validation_size\": {}, \"test_size\": {},\n  \"validation_only\": {}, \"profile_training\": {}, \"test_evaluated\": {}, \"test_correct\": {}, \"test_accuracy_pct\": {}, \"wall_ms\": {}, \"peak_rss_kb\": {}, \"dataset_loading_ms\": {}, \"model_initialization_ms\": {}, \"test_evaluation_ms\": {},\n  \"learning_curve\": [{}]\n}}\n",
        cfg.smoke,
        cfg.ci_sample,
        cfg.seed,
        cfg.split_seed,
        cfg.epochs,
        cfg.batch,
        architecture_kind,
        cfg.train_limit
            .map_or("null".to_string(), |n| n.to_string()),
        cfg.validation_limit
            .map_or("null".to_string(), |n| n.to_string()),
        dims,
        cfg.lr_shift,
        MOM_SHIFT,
        GRAD_CLIP,
        data.train_ids.len(),
        data.validation_ids.len(),
        data.test.len(),
        cfg.validation_only,
        cfg.profile_training,
        test_correct.is_some(),
        test_correct_json,
        test_accuracy_json,
        total_ms,
        rss,
        dataset_loading_ms,
        model_initialization_ms,
        test_evaluation_ms,
        epochs.join(","),
    );
    if let Some(parent) = cfg.report.parent() {
        fs::create_dir_all(parent).expect("create report directory");
    }
    fs::write(&cfg.report, payload).expect("write report JSON");
    Ok(())
}
