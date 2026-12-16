//! Train an integer classifier on the official CIFAR-100 binary files.
//! See docs/CIFAR100.md for the recipe and evaluation protocol.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::time::Instant;

use integers::dyadic::requantize;
use integers::nn::{Linear, ReLU, Sequential, research::cross_entropy};
use integers::rng::{XorShift64, seed_rng, with_rng_seed};
use integers::{Dyadic, Tensor, argmax};

const SIDE: usize = 32;
const PLANE: usize = SIDE * SIDE;
const CLASSES: usize = 100;
const COLOR_CELL: usize = 4;
const EDGE_CELL: usize = 8;
const EDGE_BINS: usize = 8;
const FEATURES: usize = 3 * (SIDE / COLOR_CELL).pow(2) + EDGE_BINS * (SIDE / EDGE_CELL).pow(2);
const SHIFT: u32 = 12;
const UNIT: i32 = 1 << SHIFT;
const BATCH: usize = 32;
const EPOCHS: usize = 15;
const LR_SHIFT: u32 = 4;
const SPLIT_SEED: u64 = 0x0123_4567_89ab_cdef;

struct Dataset {
    features: Vec<Dyadic>,
    labels: Vec<usize>,
}

impl Dataset {
    fn load(path: &Path, rows_per_class: usize) -> io::Result<Self> {
        let rows = rows_per_class * CLASSES;
        let mut file = BufReader::new(File::open(path)?);
        let mut data = Self {
            features: Vec::with_capacity(rows * FEATURES),
            labels: Vec::with_capacity(rows),
        };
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

fn inputs(data: &Dataset, rows: &[usize]) -> Tensor {
    Tensor::from_vec(
        rows.iter()
            .flat_map(|&row| data.features(row).iter().copied())
            .collect(),
        vec![rows.len(), FEATURES],
    )
}

fn evaluate(model: &mut Sequential, data: &Dataset, rows: &[usize], split: &str) {
    let mut correct = 0;
    let mut seen = [false; CLASSES];
    model.set_training(false);
    with_rng_seed(0x0caf_e100, || {
        for batch in rows.chunks(BATCH) {
            let logits = model.forward_batch(&inputs(data, batch));
            for (row, scores) in batch.iter().zip(logits.iter()) {
                let prediction = argmax(scores.data);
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
    if args.is_empty() || args.len() > 6 {
        return Err(
            "usage: cifar100 TRAIN.bin [TEST.bin|-] [SEED] [EPOCHS] [LR_SHIFT] [TRAIN_PER_CLASS]"
                .into(),
        );
    }
    let seed: u64 = args.get(2).map_or(Ok(1337), |arg| arg.parse())?;
    let epochs: usize = args.get(3).map_or(Ok(EPOCHS), |arg| arg.parse())?;
    let lr_shift: u32 = args.get(4).map_or(Ok(LR_SHIFT), |arg| arg.parse())?;
    let train_per_class: usize = args.get(5).map_or(Ok(450), |arg| arg.parse())?;
    if seed == 0 || epochs == 0 || lr_shift > 16 || !(1..=450).contains(&train_per_class) {
        return Err(
            "require nonzero seed and epochs, LR_SHIFT <= 16, TRAIN_PER_CLASS in 1..=450".into(),
        );
    }
    let start = Instant::now();
    let train = Dataset::load(Path::new(&args[0]), 500)?;
    let (mut order, validation) = split(&train.labels, train_per_class);
    seed_rng(seed);
    let mut shuffle_rng = XorShift64::new(seed.rotate_left(32));
    let mut model = Sequential::new();
    model.add(Linear::new(FEATURES, 96, SHIFT, SHIFT, 32).with_momentum(1));
    model.add(ReLU::new());
    model.add(Linear::new(96, CLASSES, SHIFT, SHIFT, 32).with_momentum(1));
    println!(
        "seed={seed} epochs={epochs} lr=2^-{lr_shift} batch={BATCH} train={} validation={}",
        order.len(),
        validation.len()
    );
    print!("epoch=0 ");
    evaluate(&mut model, &train, &validation, "validation");
    for epoch in 1..=epochs {
        model.set_training(true);
        shuffle(&mut order, &mut shuffle_rng);
        let mut correct = 0;
        let mut loss_sum = 0.0;
        for batch in order.chunks(BATCH) {
            let labels: Vec<_> = batch.iter().map(|&row| train.labels[row]).collect();
            model.zero_grad();
            let logits = model.forward_batch(&inputs(&train, batch));
            let (loss, mut gradient) = cross_entropy(&logits, &labels);
            // Bound the gradient accumulator scale. Keeping Q16 preserves
            // small non-target gradients without risking Q30 batch sums.
            for value in &mut gradient.data {
                *value = requantize(*value, 16, i32::MIN, i32::MAX).0;
            }
            model.backward_batch(&gradient);
            model.update(lr_shift);
            correct += logits
                .iter()
                .zip(&labels)
                .filter(|(row, label)| argmax(row.data) == **label)
                .count();
            loss_sum += loss.data.iter().map(|value| value.to_f64()).sum::<f64>();
        }
        print!(
            "epoch={epoch} train={correct}/{} loss={:.4} elapsed={:.1}s ",
            order.len(),
            loss_sum / order.len() as f64,
            start.elapsed().as_secs_f64()
        );
        evaluate(&mut model, &train, &validation, "validation");
    }
    drop(train);
    if let Some(path) = args.get(1).filter(|arg| arg.as_str() != "-") {
        let test = Dataset::load(Path::new(path), 100)?;
        evaluate(
            &mut model,
            &test,
            &(0..test.labels.len()).collect::<Vec<_>>(),
            "test",
        );
    }
    println!("total={:.1}s", start.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
