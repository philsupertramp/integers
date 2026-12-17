//! Train an integer classifier on the official CIFAR-100 binary files.
//! See docs/CIFAR100.md for the recipe and evaluation protocol.

#[cfg(test)]
#[path = "../tests/support/trainer_conformance.rs"]
mod trainer_conformance;

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use integers::dyadic::requantize;
use integers::nn::{
    Linear, ReLU, Sequential,
    research::{Affine, Norm, Precision, cross_entropy},
    training::{BatchReport, TrainableModel, Trainer, TrainingCheckpoint},
};
use integers::rng::{XorShift64, seed_rng, with_rng_seed};
use integers::{Dyadic, Tensor, argmax};

#[path = "cifar100/fp32.rs"]
mod fp32;
// This runner uses only the CIFAR arms of the shared CNN oracle.
#[allow(dead_code)]
#[path = "../experiments/cnn_reference.rs"]
mod cnn_reference;
use cnn_reference::CifarArchitecture;

const SIDE: usize = 32;
const PLANE: usize = SIDE * SIDE;
const CLASSES: usize = 100;
const COLOR_CELL: usize = 4;
const EDGE_CELL: usize = 8;
const EDGE_BINS: usize = 8;
const COLOR_GRID: usize = SIDE / COLOR_CELL;
const EDGE_GRID: usize = SIDE / EDGE_CELL;
const COLOR_FEATURES: usize = 3 * COLOR_GRID.pow(2);
const FEATURES: usize = COLOR_FEATURES + EDGE_BINS * EDGE_GRID.pow(2);
const SHIFT: u32 = 12;
const UNIT: i32 = 1 << SHIFT;
const BATCH: usize = 32;
const LR_SHIFT: u32 = 4;
const SPLIT_SEED: u64 = 0x0123_4567_89ab_cdef;

struct Recipe {
    seed: u64,
    epochs: usize,
    width: usize,
    augmentation: &'static str,
    activation: &'static str,
    evaluation: &'static str,
}

const CONTROL: Recipe = Recipe {
    seed: 1337,
    epochs: 15,
    width: 96,
    augmentation: "plain",
    activation: "relu",
    evaluation: "single",
};

const WIDER: Recipe = Recipe {
    seed: 7477,
    epochs: 25,
    width: 256,
    augmentation: "crop",
    activation: "layer-norm",
    evaluation: "mirror",
};

const SPATIAL: Recipe = Recipe {
    seed: 7477,
    epochs: 15,
    width: 12,
    augmentation: "crop",
    activation: "batch-norm",
    evaluation: "single",
};

fn resnet_shift(epoch: usize) -> u32 {
    match epoch {
        1..=5 => 8 - epoch as u32,
        6..=100 => 3,
        101..=150 => 6,
        151..=180 => 9,
        181..=200 => 12,
        _ => panic!("schedule requires epochs 1..=200"),
    }
}

fn rate_for_config(scheduled: bool, shift: u32) -> String {
    if scheduled {
        "step200".into()
    } else {
        format!("2^-{shift}")
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Features,
    Pixels,
}

impl InputKind {
    fn append(self, pixels: &[u8], output: &mut Vec<Dyadic>) {
        match self {
            Self::Features => extract_features(pixels, output),
            Self::Pixels => {
                output.extend(pixels.iter().map(|&v| Dyadic::new(i32::from(v) - 128, 7)))
            }
        }
    }
}

struct Dataset {
    features: Vec<Dyadic>,
    labels: Vec<usize>,
    pixels: Vec<u8>,
    input: InputKind,
    fingerprint: u64,
}

impl Dataset {
    fn load(path: &Path, rows_per_class: usize, input: InputKind, crop: bool) -> io::Result<Self> {
        let rows = rows_per_class * CLASSES;
        let mut file = BufReader::new(File::open(path)?);
        let mut data = Self {
            features: Vec::new(),
            labels: Vec::with_capacity(rows),
            pixels: Vec::new(),
            input,
            fingerprint: 0xcbf2_9ce4_8422_2325,
        };
        if input == InputKind::Features {
            data.features.reserve_exact(rows * FEATURES);
        }
        let keep_pixels = crop || input == InputKind::Pixels;
        if keep_pixels {
            data.pixels.reserve_exact(rows * 3 * PLANE);
        }
        let mut record = [0; 2 + 3 * PLANE];
        let mut counts = [0; CLASSES];
        for _ in 0..rows {
            file.read_exact(&mut record)?;
            for byte in &record {
                data.fingerprint =
                    (data.fingerprint ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            let label = usize::from(record[1]); // fine label, after the coarse label
            let count = counts.get_mut(label).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid CIFAR-100 fine label")
            })?;
            *count += 1;
            data.labels.push(label);
            if input == InputKind::Features {
                extract_features(&record[2..], &mut data.features);
            }
            if keep_pixels {
                data.pixels.extend_from_slice(&record[2..]);
            }
        }
        if file.read(&mut [0])? != 0 || counts != [rows_per_class; CLASSES] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected the complete balanced CIFAR-100 binary partition",
            ));
        }
        Ok(data)
    }

    fn features(&self, row: usize) -> &[Dyadic] {
        &self.features[row * FEATURES..(row + 1) * FEATURES]
    }

    fn pixels(&self, row: usize) -> &[u8] {
        &self.pixels[row * 3 * PLANE..(row + 1) * 3 * PLANE]
    }
}

fn extract_features(pixels: &[u8], out: &mut Vec<Dyadic>) {
    // Per-channel 4×4 block means, centered at the fixed 8-bit midpoint.
    for channel in pixels.as_chunks::<PLANE>().0 {
        for top in (0..SIDE).step_by(COLOR_CELL) {
            for left in (0..SIDE).step_by(COLOR_CELL) {
                let mut sum = 0;
                for y in top..top + COLOR_CELL {
                    for x in left..left + COLOR_CELL {
                        sum += i32::from(channel[y * SIDE + x]) - 128;
                    }
                }
                out.push(Dyadic::new(sum * (UNIT / 2048), SHIFT));
            }
        }
    }

    // Local histograms of directed luminance gradients. Axial directions
    // own slopes below 1/2 or above 2; diagonals own the middle range.
    let luma = |i| {
        (i32::from(pixels[i]) + 2 * i32::from(pixels[PLANE + i]) + i32::from(pixels[2 * PLANE + i]))
            / 4
    };
    for top in (0..SIDE).step_by(EDGE_CELL) {
        for left in (0..SIDE).step_by(EDGE_CELL) {
            let mut hist = [0; EDGE_BINS];
            for y in top.max(1)..(top + EDGE_CELL).min(SIDE - 1) {
                for x in left.max(1)..(left + EDGE_CELL).min(SIDE - 1) {
                    let i = y * SIDE + x;
                    let dx = luma(i + 1) - luma(i - 1);
                    let dy = luma(i + SIDE) - luma(i - SIDE);
                    let (ax, ay) = (dx.abs(), dy.abs());
                    let bin = if 2 * ay < ax {
                        usize::from(dx < 0)
                    } else if 2 * ax < ay {
                        2 + usize::from(dy < 0)
                    } else {
                        4 + 2 * usize::from(dx < 0) + usize::from(dy < 0)
                    };
                    hist[bin] += ax + ay;
                }
            }
            // The offset keeps near-flat patches from amplifying tiny edges.
            let norm = hist.iter().sum::<i32>() + 256;
            out.extend(hist.map(|mass| Dyadic::new((2 * UNIT * mass + norm / 2) / norm, SHIFT)));
        }
    }
}

fn flip_features(features: &[Dyadic], out: &mut Vec<Dyadic>) {
    let (color, edges) = features.split_at(COLOR_FEATURES);
    for row in color.as_chunks::<COLOR_GRID>().0 {
        out.extend(row.iter().rev().copied());
    }
    // Reflect the patch column and reverse the sign of dx, not dy.
    const REFLECT_BIN: [usize; EDGE_BINS] = [1, 0, 2, 3, 6, 7, 4, 5];
    for row in edges.as_chunks::<{ EDGE_GRID * EDGE_BINS }>().0 {
        for cell in row.as_chunks::<EDGE_BINS>().0.iter().rev() {
            out.extend(REFLECT_BIN.map(|bin| cell[bin]));
        }
    }
}

fn reflected_crop(input: &[u8], output: &mut [u8], top: i32, left: i32, flip: bool) {
    let reflect = |i: i32| {
        let last = SIDE as i32 - 1;
        (last - (last - i.abs()).abs()) as usize
    };
    let columns: [usize; SIDE] = std::array::from_fn(|x| {
        let x = if flip { SIDE - 1 - x } else { x };
        reflect(left + x as i32)
    });
    for (src, dst) in input
        .as_chunks::<PLANE>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<PLANE>().0)
    {
        for (y, output_row) in dst.as_chunks_mut::<SIDE>().0.iter_mut().enumerate() {
            let input_row = &src.as_chunks::<SIDE>().0[reflect(top + y as i32)];
            for (p, &x) in output_row.iter_mut().zip(&columns) {
                *p = input_row[x];
            }
        }
    }
}

fn shuffle(rows: &mut [usize], rng: &mut XorShift64) {
    for end in (1..rows.len()).rev() {
        rows.swap(end, rng.gen_range((end + 1) as u32) as usize);
    }
}

fn split(labels: &[usize], train_per_class: usize) -> (Vec<usize>, Vec<usize>) {
    let mut groups = [(); CLASSES].map(|()| Vec::new());
    for (row, &label) in labels.iter().enumerate() {
        groups[label].push(row);
    }
    let mut rng = XorShift64::new(SPLIT_SEED);
    let mut train = Vec::new();
    let mut validation = Vec::new();
    for group in &mut groups {
        shuffle(group, &mut rng);
        validation.extend_from_slice(&group[..50]);
        train.extend_from_slice(&group[50..50 + train_per_class]);
    }
    (train, validation)
}

enum Augmentation {
    Plain,
    Mirror,
    Flip(XorShift64),
    Crop(XorShift64),
}

impl Augmentation {
    fn state(&self) -> u64 {
        match self {
            Self::Plain | Self::Mirror => 0,
            Self::Flip(rng) | Self::Crop(rng) => rng.state(),
        }
    }

    fn restore(&mut self, state: u64) -> Result<(), String> {
        match self {
            Self::Plain | Self::Mirror if state == 0 => Ok(()),
            Self::Plain | Self::Mirror => Err("unexpected augmentation RNG state".into()),
            Self::Flip(rng) | Self::Crop(rng) => rng.set_state(state).map_err(str::to_owned),
        }
    }
}

fn inputs(data: &Dataset, rows: &[usize], augmentation: &mut Augmentation) -> Tensor {
    let shape = match data.input {
        InputKind::Features => vec![rows.len(), FEATURES],
        InputKind::Pixels => vec![rows.len(), 3, SIDE, SIDE],
    };
    let mut features = Vec::with_capacity(shape.iter().product());
    // Reuse a single crop scratch buffer for the batch. The previous loop
    // allocated and zero-filled an entire RGB image for every augmented row.
    let mut cropped = [0; 3 * PLANE];
    for &row in rows {
        let (top, left, flip) = match augmentation {
            Augmentation::Plain => (0, 0, false),
            Augmentation::Mirror => (0, 0, true),
            Augmentation::Flip(rng) => (0, 0, rng.gen_range(2) == 1),
            Augmentation::Crop(rng) => {
                let top = rng.gen_range(9) as i32 - 4;
                let left = rng.gen_range(9) as i32 - 4;
                (top, left, rng.gen_range(2) == 1)
            }
        };
        if top == 0 && left == 0 && data.input == InputKind::Features {
            if flip {
                flip_features(data.features(row), &mut features);
            } else {
                features.extend_from_slice(data.features(row));
            }
        } else if top == 0 && left == 0 && !flip {
            data.input.append(data.pixels(row), &mut features);
        } else {
            reflected_crop(data.pixels(row), &mut cropped, top, left, flip);
            data.input.append(&cropped, &mut features);
        }
    }
    Tensor::from_vec(features, shape)
}

enum Backend {
    Integer(Sequential),
    Adaptive(Sequential),
    Fp32(Box<fp32::Reference>),
    Fp32Spatial(cnn_reference::CnnFp32),
}

struct ResumeState {
    next_epoch: usize,
}

struct CheckpointConfig<'a> {
    path: &'a str,
    architecture: &'a str,
    backend: &'a str,
    seed: u64,
    lr: &'a str,
    train_per_class: usize,
    width: usize,
    augmentation: &'a str,
    activation: &'a str,
    evaluation: &'a str,
    test_path: &'a str,
    fingerprint: u64,
}

fn checkpoint_config(c: CheckpointConfig<'_>) -> String {
    format!(
        "v1|data={}|fingerprint={:016x}|test={}|arch={}|backend={}|seed={}|lr={}|per_class={}|width={}|aug={}|activation={}|eval={}|batch={BATCH}",
        c.path,
        c.fingerprint,
        c.test_path,
        c.architecture,
        c.backend,
        c.seed,
        c.lr,
        c.train_per_class,
        c.width,
        c.augmentation,
        c.activation,
        c.evaluation
    )
}

fn save_checkpoint(
    path: &Path,
    config: &str,
    next_epoch: usize,
    model: &Backend,
    order: &[usize],
    shuffle_rng: &XorShift64,
    augmentation: &Augmentation,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut sampler = integers::checkpoint::Writer::default();
    sampler.u64(order.len() as u64);
    for &row in order {
        sampler.u64(row as u64);
    }
    sampler.u64(shuffle_rng.state());
    sampler.u64(augmentation.state());
    sampler.u64(integers::rng::rng_state());
    TrainingCheckpoint::capture(model, next_epoch, sampler.0)?.save(path, config)
}

fn load_checkpoint(
    path: &Path,
    config: &str,
    model: &mut Backend,
    order: &mut [usize],
    shuffle_rng: &mut XorShift64,
    augmentation: &mut Augmentation,
) -> Result<ResumeState, Box<dyn std::error::Error>> {
    let checkpoint = TrainingCheckpoint::load(path, config)?;
    let mut reader = integers::checkpoint::Reader::new(&checkpoint.sampler_state);
    reader.expect_len(order.len())?;
    for row in order.iter_mut() {
        *row = usize::try_from(reader.u64()?)?;
    }
    let shuffle_state = reader.u64()?;
    let augmentation_state = reader.u64()?;
    let arithmetic_state = reader.u64()?;
    reader.finish()?;

    shuffle_rng.set_state(shuffle_state)?;
    augmentation.restore(augmentation_state)?;
    checkpoint.restore(model)?;
    integers::rng::restore_rng_state(arithmetic_state)?;
    Ok(ResumeState {
        next_epoch: checkpoint.next_epoch,
    })
}

fn blended_class(first: &[Dyadic], second: &[Dyadic]) -> usize {
    // Both rows have a shared scale (s <= 30). Compare exact sums without
    // averaging or clipping them into i32 storage.
    let scale = first[0].s.max(second[0].s);
    first
        .iter()
        .zip(second)
        .enumerate()
        .max_by_key(|(_, (a, b))| {
            (i64::from(a.v) << (scale - a.s)) + (i64::from(b.v) << (scale - b.s))
        })
        .expect("at least one class")
        .0
}

impl Backend {
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::Integer(model) | Self::Adaptive(model) => model.save_training_state(),
            Self::Fp32(model) => model.save_training_state(),
            Self::Fp32Spatial(model) => model.save_training_state(),
        }
    }

    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        match self {
            Self::Integer(model) | Self::Adaptive(model) => model.load_training_state(state),
            Self::Fp32(model) => model.load_training_state(state),
            Self::Fp32Spatial(model) => model.load_training_state(state),
        }
    }

    fn new(name: &str, width: usize, layer_norm: bool) -> Result<Self, Box<dyn std::error::Error>> {
        if name == "integer" && layer_norm {
            return Err("layer normalization requires the adaptive or fp32 backend".into());
        }
        let hidden = Linear::new(FEATURES, width, SHIFT, SHIFT, 32).with_momentum(1);
        let output = Linear::new(width, CLASSES, SHIFT, SHIFT, 32).with_momentum(1);
        match name {
            "integer" => {
                let mut model = Sequential::new();
                model.add(hidden);
                model.add(ReLU::new());
                model.add(output);
                Ok(Self::Integer(model))
            }
            "adaptive" => {
                let mut model = Sequential::new();
                let precision = Precision::Adaptive(32);
                model.add(
                    Affine::linear(hidden.weights, hidden.biases, precision).with_momentum(1, 1),
                );
                if layer_norm {
                    model.add(Norm::layer(width));
                }
                model.add(ReLU::new());
                model.add(
                    Affine::linear(output.weights, output.biases, precision).with_momentum(1, 1),
                );
                Ok(Self::Adaptive(model))
            }
            "fp32" => Ok(Self::Fp32(Box::new(fp32::Reference::new(
                &hidden, &output, layer_norm,
            )))),
            _ => Err("backend must be integer, adaptive, or fp32".into()),
        }
    }

    fn predict(&mut self, inputs: &Tensor, mirrored: Option<&Tensor>) -> Vec<usize> {
        match self {
            Self::Integer(model) | Self::Adaptive(model) => {
                model.set_training(false);
                let logits = model.forward_batch(inputs);
                if let Some(mirrored) = mirrored {
                    let flipped_logits = model.forward_batch(mirrored);
                    logits
                        .iter()
                        .zip(flipped_logits.iter())
                        .map(|(row, flipped)| blended_class(row.data, flipped.data))
                        .collect()
                } else {
                    logits.iter().map(|row| argmax(row.data)).collect()
                }
            }
            Self::Fp32(model) => model.predict(inputs, mirrored),
            Self::Fp32Spatial(model) => model.cifar_predictions(inputs, mirrored),
        }
    }

    fn train(
        &mut self,
        inputs: &Tensor,
        labels: &[usize],
        lr_shift: u32,
        profile_layers: bool,
    ) -> (usize, f64, Vec<(String, u128)>) {
        let (model, fixed_scale) = match self {
            Self::Integer(model) => (model, true),
            Self::Adaptive(model) => (model, false),
            Self::Fp32(model) => {
                let started = Instant::now();
                let (correct, loss) = model.train(inputs, labels, lr_shift);
                return (
                    correct,
                    loss,
                    vec![("FP32 reference batch".into(), started.elapsed().as_nanos())],
                );
            }
            Self::Fp32Spatial(model) => {
                let started = Instant::now();
                let (correct, loss) = model.train_cifar_batch(inputs, labels, lr_shift);
                return (
                    correct,
                    loss,
                    vec![(
                        "FP32 spatial reference batch".into(),
                        started.elapsed().as_nanos(),
                    )],
                );
            }
        };
        model.set_training(true);
        model.zero_grad();
        if profile_layers {
            for layer in &mut model.layers {
                layer.set_profile_enabled(true);
            }
        }
        let mut forward_ns = vec![0; model.layers.len()];
        let mut backward_ns = vec![0; model.layers.len()];
        let mut update_ns = vec![0; model.layers.len()];
        let logits = if profile_layers {
            model.forward_batch_timed(inputs, &mut forward_ns)
        } else {
            model.forward_batch(inputs)
        };
        let (loss, mut gradient) = cross_entropy(&logits, labels);
        // Bound the gradient accumulator scale. Keeping Q16 preserves
        // small non-target gradients without risking Q30 batch sums.
        if fixed_scale {
            for value in &mut gradient.data {
                *value = requantize(*value, 16, i32::MIN, i32::MAX).0;
            }
        }
        if profile_layers {
            model.backward_batch_timed(&gradient, &mut backward_ns);
            model.update_timed(lr_shift, &mut update_ns);
        } else {
            model.backward_batch(&gradient);
            model.update(lr_shift);
        }
        let correct = logits
            .iter()
            .zip(labels)
            .filter(|(row, label)| argmax(row.data) == **label)
            .count();
        let loss_sum = loss.data.iter().map(|value| value.to_f64()).sum();
        let layers = if profile_layers {
            let mut timings: Vec<_> = model
                .layers
                .iter()
                .enumerate()
                .map(|(i, layer)| {
                    (
                        format!("{}[{}]", layer.name(), i),
                        forward_ns[i] + backward_ns[i] + update_ns[i],
                    )
                })
                .collect();
            for (i, layer) in model.layers.iter_mut().enumerate() {
                timings.extend(
                    layer
                        .take_profile_ns()
                        .into_iter()
                        .map(|(name, ns)| (format!("{}[{i}]/{name}", layer.name()), ns)),
                );
                layer.set_profile_enabled(false);
            }
            timings
        } else {
            Vec::new()
        };
        (correct, loss_sum, layers)
    }
}

impl TrainableModel for Backend {
    fn train_batch(
        &mut self,
        inputs: &Tensor,
        labels: &[usize],
        learning_rate_shift: u32,
        profile_layers: bool,
    ) -> Result<BatchReport, String> {
        let (correct, loss_sum, layer_ns) =
            Backend::train(self, inputs, labels, learning_rate_shift, profile_layers);
        Ok(BatchReport {
            correct,
            loss_sum,
            layer_ns,
        })
    }

    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        Backend::save_training_state(self)
    }

    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        Backend::load_training_state(self, state)
    }
}

fn evaluate(model: &mut Backend, data: &Dataset, rows: &[usize], split: &str, mirror: bool) {
    let mut correct = 0;
    let mut seen = [false; CLASSES];
    with_rng_seed(0x0caf_e100, || {
        for batch in rows.chunks(BATCH) {
            let original = inputs(data, batch, &mut Augmentation::Plain);
            let mirrored = mirror.then(|| inputs(data, batch, &mut Augmentation::Mirror));
            for (row, prediction) in batch
                .iter()
                .zip(model.predict(&original, mirrored.as_ref()))
            {
                correct += usize::from(prediction == data.labels[*row]);
                seen[prediction] = true;
            }
        }
    });
    println!(
        "{split}={correct}/{} ({:.2}%) predicted_classes={}",
        rows.len(),
        100.0 * correct as f64 / rows.len() as f64,
        seen.into_iter().filter(|&value| value).count()
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (architecture, args) = match args.as_slice() {
        [option, architecture, trailing @ ..] if option == "--architecture" => {
            (architecture.as_str(), trailing)
        }
        _ => ("mlp", args.as_slice()),
    };
    if args.is_empty() || args.len() > 11 {
        return Err(
            "usage: cifar100 [--architecture mlp|resnet20|residual|residual-deep|bottleneck|plain-spatial] TRAIN.bin [TEST.bin|-] [SEED] [EPOCHS] [LR_SHIFT|step200] [TRAIN_PER_CLASS] [integer|adaptive|fp32] [WIDTH] [plain|flip|crop] [relu|layer-norm|batch-norm] [single|mirror]"
                .into(),
        );
    }
    let backend = args.get(6).map_or("adaptive", String::as_str);
    let spatial = match architecture {
        "mlp" => None,
        "resnet20" => Some(CifarArchitecture::ResNet20),
        "residual" => Some(CifarArchitecture::Residual),
        "residual-deep" => Some(CifarArchitecture::DeepResidual),
        "bottleneck" => Some(CifarArchitecture::Bottleneck),
        "plain-spatial" => Some(CifarArchitecture::Plain),
        _ => return Err("unknown CIFAR-100 architecture".into()),
    };
    let recipe = match (spatial, backend) {
        (Some(CifarArchitecture::ResNet20), "adaptive" | "fp32") => Recipe {
            width: 16,
            epochs: 25,
            ..SPATIAL
        },
        (Some(_), "adaptive" | "fp32") => SPATIAL,
        (Some(_), _) => {
            return Err("spatial architectures require the adaptive or fp32 backend".into());
        }
        (None, "integer") => CONTROL,
        (None, _) => WIDER,
    };
    let seed: u64 = args.get(2).map_or(Ok(recipe.seed), |arg| arg.parse())?;
    let epochs: usize = args.get(3).map_or(Ok(recipe.epochs), |arg| arg.parse())?;
    let scheduled = args.get(4).is_some_and(|s| s == "step200");
    let lr_shift: u32 = if scheduled {
        if epochs > 200 {
            return Err("step200 supports at most 200 epochs".into());
        }
        resnet_shift(1)
    } else {
        args.get(4).map_or(Ok(LR_SHIFT), |arg| arg.parse())?
    };
    let train_per_class: usize = args.get(5).map_or(Ok(450), |arg| arg.parse())?;
    let width: usize = args.get(7).map_or(Ok(recipe.width), |arg| arg.parse())?;
    let augmentation = args.get(8).map_or(recipe.augmentation, String::as_str);
    let max_width = if spatial.is_some() { 32 } else { 1024 };
    if seed == 0
        || epochs == 0
        || lr_shift > 16
        || !(1..=450).contains(&train_per_class)
        || !(1..=max_width).contains(&width)
    {
        return Err(
            format!("require nonzero seed and epochs, LR_SHIFT <= 16, TRAIN_PER_CLASS in 1..=450, and WIDTH in 1..={max_width}").into(),
        );
    }
    let mut transform = match augmentation {
        "plain" => Augmentation::Plain,
        "flip" => Augmentation::Flip(XorShift64::new(seed.rotate_left(17))),
        "crop" => Augmentation::Crop(XorShift64::new(seed.rotate_left(17))),
        _ => return Err("augmentation must be plain, flip, or crop".into()),
    };
    let activation = args.get(9).map_or(recipe.activation, String::as_str);
    let layer_norm = match (spatial, activation) {
        (None, "relu") | (Some(_), "batch-norm") => false,
        (None, "layer-norm") => true,
        _ => {
            return Err(
                "use relu/layer-norm for mlp and batch-norm for spatial architectures".into(),
            );
        }
    };
    let evaluation = args.get(10).map_or(recipe.evaluation, String::as_str);
    let mirror = match evaluation {
        "single" => false,
        "mirror" => true,
        _ => return Err("evaluation must be single or mirror".into()),
    };
    let start = Instant::now();
    let profile = std::env::var("INTEGER_PROFILE").is_ok_and(|v| v != "0");
    let budget = std::env::var("INTEGER_TIME_BUDGET_SECS")
        .ok()
        .map(|v| v.parse::<u64>())
        .transpose()?
        .map(std::time::Duration::from_secs);
    let trainer = Trainer::new(BATCH, budget, profile);
    seed_rng(seed);
    let model_started = Instant::now();
    let (mut model, input) = if let Some(architecture) = spatial {
        let (integer, fp32) = cnn_reference::build_cifar_spatial(width, architecture);
        let model = if backend == "fp32" {
            Backend::Fp32Spatial(fp32)
        } else {
            Backend::Adaptive(integer)
        };
        (model, InputKind::Pixels)
    } else {
        (
            Backend::new(backend, width, layer_norm)?,
            InputKind::Features,
        )
    };
    let model_init = model_started.elapsed();
    let dataset_started = Instant::now();
    let train = Dataset::load(
        Path::new(&args[0]),
        500,
        input,
        matches!(transform, Augmentation::Crop(_)),
    )?;
    let dataset_load = dataset_started.elapsed();
    let (mut order, validation) = split(&train.labels, train_per_class);
    let mut shuffle_rng = XorShift64::new(seed.rotate_left(32));
    let checkpoint_path = std::env::var_os("INTEGER_CHECKPOINT_PATH").map(std::path::PathBuf::from);
    let resume = std::env::var("INTEGER_RESUME").is_ok_and(|v| v == "1");
    if resume && checkpoint_path.is_none() {
        return Err("INTEGER_RESUME=1 requires INTEGER_CHECKPOINT_PATH".into());
    }
    let config = checkpoint_config(CheckpointConfig {
        path: &args[0],
        architecture,
        backend,
        seed,
        lr: &rate_for_config(scheduled, lr_shift),
        train_per_class,
        width,
        augmentation,
        activation,
        evaluation,
        test_path: args.get(1).map_or("-", String::as_str),
        fingerprint: train.fingerprint,
    });
    let resume_state = if resume {
        Some(load_checkpoint(
            checkpoint_path.as_deref().expect("checked above"),
            &config,
            &mut model,
            &mut order,
            &mut shuffle_rng,
            &mut transform,
        )?)
    } else {
        None
    };
    let rate = if scheduled {
        "step200".to_owned()
    } else {
        format!("2^-{lr_shift}")
    };
    println!(
        "architecture={architecture} backend={backend} width={width} augmentation={augmentation} activation={activation} evaluation={evaluation} seed={seed} epochs={epochs} lr={rate} batch={BATCH} train={} validation={} profile={profile} budget_secs={}",
        order.len(),
        validation.len(),
        budget.map_or_else(|| "none".to_owned(), |d| d.as_secs().to_string())
    );
    if let Some(state) = &resume_state {
        println!("resumed_next_epoch={}", state.next_epoch);
    }
    if profile {
        println!(
            "profile_setup model_init_ms={} dataset_load_ms={}",
            model_init.as_millis(),
            dataset_load.as_millis()
        );
    }
    print!("epoch=0 ");
    let eval_started = Instant::now();
    evaluate(&mut model, &train, &validation, "validation", mirror);
    if profile {
        println!(
            "profile_initial_eval_ms={}",
            eval_started.elapsed().as_millis()
        );
    }
    let first_epoch = resume_state.map_or(1, |state| state.next_epoch);
    for epoch in first_epoch..=epochs {
        let epoch_started = Instant::now();
        let lr_shift = if scheduled {
            resnet_shift(epoch)
        } else {
            lr_shift
        };
        shuffle(&mut order, &mut shuffle_rng);
        let report = trainer.train_epoch(&mut model, &order, &train.labels, lr_shift, |batch| {
            inputs(&train, batch, &mut transform)
        })?;
        print!(
            "epoch={epoch} train={}/{} loss={:.4} elapsed={:.1}s ",
            report.correct,
            report.samples,
            report.loss_sum / report.samples as f64,
            trainer.elapsed().as_secs_f64()
        );
        if profile {
            print!(
                "profile_input_ms={} profile_train_ms={} profile_epoch_ms={} ",
                report.input_ns / 1_000_000,
                report.train_ns / 1_000_000,
                epoch_started.elapsed().as_millis()
            );
            let mut hottest: Vec<_> = report.layer_ns.iter().collect();
            hottest.sort_unstable_by_key(|(_, nanos)| std::cmp::Reverse(*nanos));
            for (name, nanos) in hottest.into_iter().take(5) {
                print!("profile_layer={name}:{:.3}ms ", *nanos as f64 / 1e6);
            }
        }
        if scheduled {
            print!("lr=2^-{lr_shift} ");
        }
        let eval_started = Instant::now();
        evaluate(&mut model, &train, &validation, "validation", mirror);
        if profile {
            println!("profile_eval_ms={}", eval_started.elapsed().as_millis());
        }
        if let Some(path) = &checkpoint_path {
            save_checkpoint(
                path,
                &config,
                epoch + 1,
                &model,
                &order,
                &shuffle_rng,
                &transform,
            )?;
            println!(
                "checkpoint_saved={} next_epoch={}",
                path.display(),
                epoch + 1
            );
        }
        if trainer.budget_expired() {
            println!(
                "stopped_at_epoch={epoch} reason=time_budget elapsed_secs={:.1} checkpoint={}",
                start.elapsed().as_secs_f64(),
                checkpoint_path
                    .as_deref()
                    .map_or_else(|| "none".into(), |p| p.display().to_string())
            );
            return Ok(());
        }
    }
    drop(train);
    if let Some(path) = args.get(1).filter(|arg| arg.as_str() != "-") {
        let test = Dataset::load(Path::new(path), 100, input, false)?;
        evaluate(
            &mut model,
            &test,
            &(0..test.labels.len()).collect::<Vec<_>>(),
            "test",
            mirror,
        );
    }
    println!("total={:.1}s", start.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step200_uses_one_based_epoch_boundaries() {
        assert_eq!(
            [1, 2, 3, 4, 5, 6, 100, 101, 150, 151, 180, 181, 200].map(resnet_shift),
            [7, 6, 5, 4, 3, 3, 3, 6, 6, 9, 9, 12, 12]
        );
    }

    #[test]
    fn cifar_checkpoint_file_restores_sampler_and_augmentation_rngs() {
        let path = std::env::temp_dir().join(format!(
            "integers-cifar100-sampler-resume-{}.bin",
            std::process::id()
        ));
        let config = "cifar100-sampler-state-regression";
        seed_rng(404);
        let model = Backend::new("integer", 2, false).unwrap();
        let mut order = [4, 2, 1, 3];
        let mut shuffle_rng = XorShift64::new(505);
        let mut augmentation = Augmentation::Crop(XorShift64::new(606));
        let expected_shuffle = shuffle_rng.state();
        let expected_augmentation = augmentation.state();
        let expected_arithmetic = integers::rng::rng_state();
        save_checkpoint(
            &path,
            config,
            7,
            &model,
            &order,
            &shuffle_rng,
            &augmentation,
        )
        .unwrap();

        order.fill(0);
        shuffle_rng.set_state(707).unwrap();
        augmentation.restore(808).unwrap();
        seed_rng(909);
        let mut restored = Backend::new("integer", 2, false).unwrap();
        let mut restored_order = [0; 4];
        let mut restored_shuffle_rng = XorShift64::new(1);
        let mut restored_augmentation = Augmentation::Crop(XorShift64::new(2));
        let resume = load_checkpoint(
            &path,
            config,
            &mut restored,
            &mut restored_order,
            &mut restored_shuffle_rng,
            &mut restored_augmentation,
        )
        .unwrap();
        assert_eq!(resume.next_epoch, 7);
        assert_eq!(restored_order, [4, 2, 1, 3]);
        assert_eq!(restored_shuffle_rng.state(), expected_shuffle);
        assert_eq!(restored_augmentation.state(), expected_augmentation);
        assert_eq!(integers::rng::rng_state(), expected_arithmetic);
        assert_eq!(
            restored.save_training_state().unwrap(),
            model.save_training_state().unwrap()
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn adaptive_and_fp32_backends_learn_the_same_separable_batch() {
        let rows = 8;
        let batch = Tensor::from_vec(
            (0..rows * FEATURES)
                .map(|i| {
                    let signal = if i / FEATURES < rows / 2 { UNIT } else { -UNIT };
                    Dyadic::new(if i % FEATURES < 32 { signal } else { 0 }, SHIFT)
                })
                .collect(),
            vec![rows, FEATURES],
        );
        let labels = [0, 0, 0, 0, 1, 1, 1, 1];
        for backend in ["adaptive", "fp32"] {
            seed_rng(1337);
            let mut model = Backend::new(backend, 8, true).unwrap();
            let (_, initial_loss, _) = model.train(&batch, &labels, 4, false);
            for _ in 0..15 {
                model.train(&batch, &labels, 4, false);
            }
            let (correct, loss, _) = model.train(&batch, &labels, 4, false);
            assert_eq!(correct, rows, "{backend}");
            assert!(loss < initial_loss / 2.0, "{backend} loss={loss}");
        }
    }

    #[test]
    fn generic_trainer_profiles_budgets_and_resumes_each_cifar_architecture_family() {
        let scenarios = [
            ("mlp-integer", None, "integer"),
            ("mlp", None, "adaptive"),
            ("mlp-fp32", None, "fp32"),
            ("residual", Some(CifarArchitecture::Residual), "adaptive"),
            ("residual-fp32", Some(CifarArchitecture::Residual), "fp32"),
            (
                "residual-deep",
                Some(CifarArchitecture::DeepResidual),
                "adaptive",
            ),
            (
                "residual-deep-fp32",
                Some(CifarArchitecture::DeepResidual),
                "fp32",
            ),
            (
                "bottleneck",
                Some(CifarArchitecture::Bottleneck),
                "adaptive",
            ),
            (
                "bottleneck-fp32",
                Some(CifarArchitecture::Bottleneck),
                "fp32",
            ),
            ("plain-spatial", Some(CifarArchitecture::Plain), "adaptive"),
            ("plain-spatial-fp32", Some(CifarArchitecture::Plain), "fp32"),
            (
                "resnet20-adaptive",
                Some(CifarArchitecture::ResNet20),
                "adaptive",
            ),
            ("resnet20-fp32", Some(CifarArchitecture::ResNet20), "fp32"),
        ];
        let labels = [0, 1];
        let order = [0, 1];
        let lr_shift = 4;

        for (case, architecture, backend_name) in scenarios {
            let input = if architecture.is_some() {
                Tensor::from_vec(
                    (0..2 * 3 * SIDE * SIDE)
                        .map(|i| Dyadic::new((i as i32 % 31) - 15, 7))
                        .collect(),
                    vec![2, 3, SIDE, SIDE],
                )
            } else {
                Tensor::from_vec(
                    (0..2 * FEATURES)
                        .map(|i| Dyadic::new((i as i32 % 31) - 15, SHIFT))
                        .collect(),
                    vec![2, FEATURES],
                )
            };
            let build = || -> Backend {
                if let Some(architecture) = architecture {
                    let (integer, fp32) = cnn_reference::build_cifar_spatial(1, architecture);
                    if backend_name == "fp32" {
                        Backend::Fp32Spatial(fp32)
                    } else {
                        Backend::Adaptive(integer)
                    }
                } else {
                    Backend::new(backend_name, 2, backend_name != "integer").unwrap()
                }
            };
            let prepare = |rows: &[usize]| {
                let sample_size = input.shape[1..].iter().product::<usize>();
                Tensor::from_vec(
                    rows.iter()
                        .flat_map(|&row| {
                            input.data[row * sample_size..(row + 1) * sample_size]
                                .iter()
                                .copied()
                        })
                        .collect(),
                    std::iter::once(rows.len())
                        .chain(input.shape[1..].iter().copied())
                        .collect(),
                )
            };

            super::trainer_conformance::assert_trainer_conformance(
                case,
                build,
                &order,
                &labels,
                2,
                lr_shift,
                || {
                    let input = &input;
                    move |rows: &[usize]| {
                        let sample_size = input.shape[1..].iter().product::<usize>();
                        Tensor::from_vec(
                            rows.iter()
                                .flat_map(|&row| {
                                    input.data[row * sample_size..(row + 1) * sample_size]
                                        .iter()
                                        .copied()
                                })
                                .collect(),
                            std::iter::once(rows.len())
                                .chain(input.shape[1..].iter().copied())
                                .collect(),
                        )
                    }
                },
                || seed_rng(0x71_0000 + case.len() as u64),
                || integers::rng::rng_state().to_le_bytes().to_vec(),
                |state| {
                    integers::rng::restore_rng_state(u64::from_le_bytes(
                        state.try_into().map_err(|_| "bad RNG state".to_string())?,
                    ))
                    .map_err(str::to_owned)
                },
            );

            seed_rng(0x71_0000 + case.len() as u64);
            let mut uninterrupted = build();
            let baseline_trainer = Trainer::new(2, None, true);
            let baseline = baseline_trainer
                .fit_epochs(
                    &mut uninterrupted,
                    0,
                    2,
                    &order,
                    &labels,
                    lr_shift,
                    &prepare,
                    |_, _, report| {
                        assert!(
                            !report.layer_ns.is_empty(),
                            "{case}: missing profile output"
                        );
                        if backend_name == "adaptive"
                            && architecture.is_some_and(|a| a != CifarArchitecture::Plain)
                        {
                            assert!(
                                report
                                    .layer_ns
                                    .iter()
                                    .any(|(name, _)| name.contains("/body/")),
                                "{case}: missing nested residual profile"
                            );
                        }
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(baseline.epochs_completed, 2, "{case}");
            let mut hottest = baseline.epoch_reports[0].layer_ns.clone();
            hottest.sort_by_key(|(_, ns)| std::cmp::Reverse(*ns));
            let nested: Vec<_> = hottest
                .iter()
                .filter(|(name, _)| name.contains("/body/") || name.contains("/projection/"))
                .take(3)
                .cloned()
                .collect();
            eprintln!(
                "trainer-profile {case} hottest={:?} nested={nested:?}",
                &hottest[..hottest.len().min(3)]
            );
            let expected_state = uninterrupted.save_training_state().unwrap();

            seed_rng(0x71_0000 + case.len() as u64);
            let mut interrupted = build();
            let budget_trainer = Trainer::new(2, Some(std::time::Duration::ZERO), true);
            let mut checkpoint = None;
            let stopped = budget_trainer
                .fit_epochs(
                    &mut interrupted,
                    0,
                    2,
                    &order,
                    &labels,
                    lr_shift,
                    &prepare,
                    |model, next_epoch, report| {
                        assert!(
                            !report.layer_ns.is_empty(),
                            "{case}: missing profile output"
                        );
                        checkpoint = Some(TrainingCheckpoint::capture(
                            model,
                            next_epoch,
                            integers::rng::rng_state().to_le_bytes().to_vec(),
                        )?);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(stopped.epochs_completed, 1, "{case}");
            assert!(stopped.budget_exhausted, "{case}");
            let checkpoint = checkpoint.expect("epoch callback must save checkpoint");
            let checkpoint_path = std::env::temp_dir().join(format!(
                "integers-cifar100-resume-{}-{case}.bin",
                std::process::id()
            ));
            checkpoint
                .save(&checkpoint_path, case)
                .unwrap_or_else(|error| panic!("{case}: checkpoint save failed: {error}"));
            let checkpoint = TrainingCheckpoint::load(&checkpoint_path, case)
                .unwrap_or_else(|error| panic!("{case}: checkpoint reload failed: {error}"));

            seed_rng(0x71_0000 + case.len() as u64);
            let mut resumed = build();
            checkpoint.restore(&mut resumed).unwrap();
            let rng_state =
                u64::from_le_bytes(checkpoint.sampler_state.as_slice().try_into().unwrap());
            integers::rng::restore_rng_state(rng_state).unwrap();
            let resume_trainer = Trainer::new(2, None, true);
            let resumed_report = resume_trainer
                .fit_epochs(
                    &mut resumed,
                    checkpoint.next_epoch,
                    2,
                    &order,
                    &labels,
                    lr_shift,
                    &prepare,
                    |_, _, report| {
                        assert!(
                            !report.layer_ns.is_empty(),
                            "{case}: missing resumed profile"
                        );
                        if backend_name == "adaptive"
                            && architecture.is_some_and(|a| a != CifarArchitecture::Plain)
                        {
                            assert!(
                                report
                                    .layer_ns
                                    .iter()
                                    .any(|(name, _)| name.contains("/body/")),
                                "{case}: missing resumed nested residual profile"
                            );
                        }
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(resumed_report.epochs_completed, 1, "{case}");
            assert_eq!(
                resumed.save_training_state().unwrap(),
                expected_state,
                "{case}: resumed state differs from uninterrupted training"
            );
            std::fs::remove_file(checkpoint_path).unwrap();
        }
    }

    #[test]
    fn reflected_view_ensemble_compares_logits_at_a_common_scale() {
        let left = [Dyadic::new(8, 2), Dyadic::new(3, 2)];
        let right = [Dyadic::new(1, 0), Dyadic::new(3, 0)];
        assert_eq!(blended_class(&left, &right), 1);
        assert_eq!(blended_class(&left, &left), 0);
    }

    #[test]
    fn flipped_features_equal_features_recomputed_on_flipped_pixels() {
        let pixels: Vec<_> = (0..3 * PLANE)
            .map(|i| (i * 13 + i / 5 * 17) as u8)
            .collect();
        let mut mirrored = pixels.clone();
        for row in mirrored.as_chunks_mut::<SIDE>().0 {
            row.reverse();
        }
        let mut original = Vec::new();
        let mut expected = Vec::new();
        let mut actual = Vec::new();
        extract_features(&pixels, &mut original);
        extract_features(&mirrored, &mut expected);
        flip_features(&original, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn reflected_crop_keeps_channels_and_mirrors_border_without_repeating_edge() {
        let pixels: Vec<_> = (0..3 * PLANE)
            .map(|i| (i / PLANE * 40 + i % SIDE) as u8)
            .collect();
        let mut crop = [0; 3 * PLANE];
        reflected_crop(&pixels, &mut crop, -4, 4, true);
        assert_eq!(&crop[..8], &[27, 28, 29, 30, 31, 30, 29, 28]);
        assert_eq!(&crop[2 * PLANE..2 * PLANE + 4], &[107, 108, 109, 110]);
        reflected_crop(&pixels, &mut crop, 0, 0, false);
        assert_eq!(crop.as_slice(), pixels);
    }

    #[test]
    fn constant_color_and_horizontal_ramp_have_expected_features() {
        let mut pixels = [128; 3 * PLANE];
        pixels[..PLANE].fill(0);
        pixels[2 * PLANE..].fill(255);
        let mut features = Vec::new();
        extract_features(&pixels, &mut features);
        assert_eq!(features.len(), FEATURES);
        assert_eq!(features[..64], [Dyadic::new(-UNIT, SHIFT); 64]);
        assert_eq!(features[64..128], [Dyadic::new(0, SHIFT); 64]);
        assert_eq!(features[128..192], [Dyadic::new(4064, SHIFT); 64]);
        assert_eq!(features[192..], [Dyadic::new(0, SHIFT); 128]);

        for (i, pixel) in pixels.iter_mut().enumerate() {
            *pixel = (i % SIDE * 8) as u8;
        }
        features.clear();
        extract_features(&pixels, &mut features);
        // The middle cell has 64 central differences of 16. Its only
        // nonzero bin is positive horizontal: 2 * 1024 / (1024 + 256).
        assert_eq!(
            &features[192 + 5 * EDGE_BINS..192 + 6 * EDGE_BINS],
            &[
                Dyadic::new(6554, SHIFT),
                Dyadic::new(0, SHIFT),
                Dyadic::new(0, SHIFT),
                Dyadic::new(0, SHIFT),
                Dyadic::new(0, SHIFT),
                Dyadic::new(0, SHIFT),
                Dyadic::new(0, SHIFT),
                Dyadic::new(0, SHIFT)
            ],
        );
    }

    #[test]
    fn stratified_validation_is_disjoint_and_independent_of_training_quota() {
        let labels: Vec<_> = (0..50_000).map(|i| i % CLASSES).collect();
        let (full, validation) = split(&labels, 450);
        let (small, small_validation) = split(&labels, 90);
        assert_eq!(validation, small_validation);
        let mut seen = vec![false; labels.len()];
        for (rows, quota) in [(&full, 450), (&validation, 50)] {
            let mut counts = [0; CLASSES];
            for &row in rows {
                assert!(!std::mem::replace(&mut seen[row], true));
                counts[labels[row]] += 1;
            }
            assert_eq!(counts, [quota; CLASSES]);
        }
        for (subset, group) in small
            .as_chunks::<90>()
            .0
            .iter()
            .zip(full.as_chunks::<450>().0)
        {
            assert_eq!(subset, &group[..90]);
        }
    }
}
