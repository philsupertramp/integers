//! Paired rounding/scale smoke experiment on bundled Iris or training-only MNIST.
#[allow(dead_code)]
#[path = "mnist_nn/mnist_loader.rs"]
mod mnist_loader;
use integers::{
    Dyadic, Tensor,
    nn::{
        Sequential,
        research::{Affine, Gelu, Norm, Precision, Residual, cross_entropy},
    },
    rng::{XorShift64, seed_rng},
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

fn main() {
    let path = std::env::args_os().nth(1);
    let images = path.is_some();
    let ((x, y), (test, labels)) = match path {
        Some(dir) => mnist(std::path::Path::new(&dir)),
        None => (
            data(include_str!("../data/iris_train.tsv")),
            data(include_str!("../data/iris_test.tsv")),
        ),
    };
    for p in [Precision::Fixed(7), Precision::Adaptive(32)] {
        for early in [true, false] {
            seed_rng(SEED);
            let mut net = model(p, early, images);
            let batch = if images { 32 } else { y.len() };
            let size = x.data.len() / y.len();
            for step in 0..100 {
                let i = step * batch % y.len();
                let mut shape = x.shape.clone();
                shape[0] = batch;
                let input = Tensor::from_vec(x.data[i * size..(i + batch) * size].to_vec(), shape);
                net.zero_grad();
                let logits = net.forward_batch(&input);
                let (_, g) = cross_entropy(&logits, &y[i..i + batch]);
                net.backward_batch(&g);
                net.update(5);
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
                labels.len()
            );
        }
    }
}
