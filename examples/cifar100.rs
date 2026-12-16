//! Train an integer classifier on the official CIFAR-100 binary files.
//! See docs/CIFAR100.md for the recipe and evaluation protocol.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use integers::dyadic::requantize;
use integers::nn::{
    Linear, ReLU, Sequential,
    research::{Affine, Norm, Precision, cross_entropy},
};
use integers::rng::{XorShift64, seed_rng, with_rng_seed};
use integers::{Dyadic, Tensor, argmax};

#[path = "cifar100/fp32.rs"]
mod fp32;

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

struct Dataset {
    features: Vec<Dyadic>,
    labels: Vec<usize>,
    pixels: Vec<u8>,
}

impl Dataset {
    fn load(path: &Path, rows_per_class: usize, keep_pixels: bool) -> io::Result<Self> {
        let rows = rows_per_class * CLASSES;
        let mut file = BufReader::new(File::open(path)?);
        let mut data = Self {
            features: Vec::with_capacity(rows * FEATURES),
            labels: Vec::with_capacity(rows),
            pixels: Vec::new(),
        };
        if keep_pixels {
            data.pixels.reserve_exact(rows * 3 * PLANE);
        }
        let mut record = [0; 2 + 3 * PLANE];
        let mut counts = [0; CLASSES];
        for _ in 0..rows {
            file.read_exact(&mut record)?;
            let label = usize::from(record[1]); // fine label, after the coarse label
            let count = counts.get_mut(label).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid CIFAR-100 fine label")
            })?;
            *count += 1;
            data.labels.push(label);
            extract_features(&record[2..], &mut data.features);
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
    Flip(XorShift64),
    Crop(XorShift64),
}

fn inputs(data: &Dataset, rows: &[usize], augmentation: &mut Augmentation) -> Tensor {
    let mut features = Vec::with_capacity(rows.len() * FEATURES);
    for &row in rows {
        match augmentation {
            Augmentation::Plain => features.extend_from_slice(data.features(row)),
            Augmentation::Flip(rng) => {
                if rng.gen_range(2) == 1 {
                    flip_features(data.features(row), &mut features);
                } else {
                    features.extend_from_slice(data.features(row));
                }
            }
            Augmentation::Crop(rng) => {
                let mut cropped = [0; 3 * PLANE];
                let top = rng.gen_range(9) as i32 - 4;
                let left = rng.gen_range(9) as i32 - 4;
                reflected_crop(
                    data.pixels(row),
                    &mut cropped,
                    top,
                    left,
                    rng.gen_range(2) == 1,
                );
                extract_features(&cropped, &mut features);
            }
        }
    }
    Tensor::from_vec(features, vec![rows.len(), FEATURES])
}

enum Backend {
    Integer(Sequential),
    Adaptive(Sequential),
    Fp32(Box<fp32::Reference>),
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
        }
    }

    fn train(&mut self, inputs: &Tensor, labels: &[usize], lr_shift: u32) -> (usize, f64) {
        let (model, fixed_scale) = match self {
            Self::Integer(model) => (model, true),
            Self::Adaptive(model) => (model, false),
            Self::Fp32(model) => return model.train(inputs, labels, lr_shift),
        };
        model.set_training(true);
        model.zero_grad();
        let logits = model.forward_batch(inputs);
        let (loss, mut gradient) = cross_entropy(&logits, labels);
        // Bound the gradient accumulator scale. Keeping Q16 preserves
        // small non-target gradients without risking Q30 batch sums.
        if fixed_scale {
            for value in &mut gradient.data {
                *value = requantize(*value, 16, i32::MIN, i32::MAX).0;
            }
        }
        model.backward_batch(&gradient);
        model.update(lr_shift);
        let correct = logits
            .iter()
            .zip(labels)
            .filter(|(row, label)| argmax(row.data) == **label)
            .count();
        let loss_sum = loss.data.iter().map(|value| value.to_f64()).sum();
        (correct, loss_sum)
    }
}

fn evaluate(model: &mut Backend, data: &Dataset, rows: &[usize], split: &str, mirror: bool) {
    let mut correct = 0;
    let mut seen = [false; CLASSES];
    with_rng_seed(0x0caf_e100, || {
        for batch in rows.chunks(BATCH) {
            let original = inputs(data, batch, &mut Augmentation::Plain);
            let mirrored = mirror.then(|| {
                let mut flipped = Vec::with_capacity(batch.len() * FEATURES);
                for &row in batch {
                    flip_features(data.features(row), &mut flipped);
                }
                Tensor::from_vec(flipped, vec![batch.len(), FEATURES])
            });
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
    if args.is_empty() || args.len() > 11 {
        return Err(
            "usage: cifar100 TRAIN.bin [TEST.bin|-] [SEED] [EPOCHS] [LR_SHIFT] [TRAIN_PER_CLASS] [integer|adaptive|fp32] [WIDTH] [plain|flip|crop] [relu|layer-norm] [single|mirror]"
                .into(),
        );
    }
    let backend = args.get(6).map_or("adaptive", String::as_str);
    let recipe = if backend == "integer" { CONTROL } else { WIDER };
    let seed: u64 = args.get(2).map_or(Ok(recipe.seed), |arg| arg.parse())?;
    let epochs: usize = args.get(3).map_or(Ok(recipe.epochs), |arg| arg.parse())?;
    let lr_shift: u32 = args.get(4).map_or(Ok(LR_SHIFT), |arg| arg.parse())?;
    let train_per_class: usize = args.get(5).map_or(Ok(450), |arg| arg.parse())?;
    let width: usize = args.get(7).map_or(Ok(recipe.width), |arg| arg.parse())?;
    let augmentation = args.get(8).map_or(recipe.augmentation, String::as_str);
    if seed == 0
        || epochs == 0
        || lr_shift > 16
        || !(1..=450).contains(&train_per_class)
        || !(1..=1024).contains(&width)
    {
        return Err(
            "require nonzero seed and epochs, LR_SHIFT <= 16, TRAIN_PER_CLASS in 1..=450, and WIDTH in 1..=1024".into(),
        );
    }
    let mut transform = match augmentation {
        "plain" => Augmentation::Plain,
        "flip" => Augmentation::Flip(XorShift64::new(seed.rotate_left(17))),
        "crop" => Augmentation::Crop(XorShift64::new(seed.rotate_left(17))),
        _ => return Err("augmentation must be plain, flip, or crop".into()),
    };
    let activation = args.get(9).map_or(recipe.activation, String::as_str);
    let layer_norm = match activation {
        "relu" => false,
        "layer-norm" => true,
        _ => return Err("activation must be relu or layer-norm".into()),
    };
    let evaluation = args.get(10).map_or(recipe.evaluation, String::as_str);
    let mirror = match evaluation {
        "single" => false,
        "mirror" => true,
        _ => return Err("evaluation must be single or mirror".into()),
    };
    let start = Instant::now();
    seed_rng(seed);
    let mut model = Backend::new(backend, width, layer_norm)?;
    let train = Dataset::load(
        Path::new(&args[0]),
        500,
        matches!(transform, Augmentation::Crop(_)),
    )?;
    let (mut order, validation) = split(&train.labels, train_per_class);
    let mut shuffle_rng = XorShift64::new(seed.rotate_left(32));
    println!(
        "backend={backend} width={width} augmentation={augmentation} activation={activation} evaluation={evaluation} seed={seed} epochs={epochs} lr=2^-{lr_shift} batch={BATCH} train={} validation={}",
        order.len(),
        validation.len()
    );
    print!("epoch=0 ");
    evaluate(&mut model, &train, &validation, "validation", mirror);
    for epoch in 1..=epochs {
        shuffle(&mut order, &mut shuffle_rng);
        let mut correct = 0;
        let mut loss_sum = 0.0;
        for batch in order.chunks(BATCH) {
            let labels: Vec<_> = batch.iter().map(|&row| train.labels[row]).collect();
            let (batch_correct, batch_loss) =
                model.train(&inputs(&train, batch, &mut transform), &labels, lr_shift);
            correct += batch_correct;
            loss_sum += batch_loss;
        }
        print!(
            "epoch={epoch} train={correct}/{} loss={:.4} elapsed={:.1}s ",
            order.len(),
            loss_sum / order.len() as f64,
            start.elapsed().as_secs_f64()
        );
        evaluate(&mut model, &train, &validation, "validation", mirror);
    }
    drop(train);
    if let Some(path) = args.get(1).filter(|arg| arg.as_str() != "-") {
        let test = Dataset::load(Path::new(path), 100, false)?;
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
            let (_, initial_loss) = model.train(&batch, &labels, 4);
            for _ in 0..15 {
                model.train(&batch, &labels, 4);
            }
            let (correct, loss) = model.train(&batch, &labels, 4);
            assert_eq!(correct, rows, "{backend}");
            assert!(loss < initial_loss / 2.0, "{backend} loss={loss}");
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
