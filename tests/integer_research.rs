use integers::{
    Dyadic, Tensor,
    nn::{Module, Sequential, research::*},
    rng::{rng_next, seed_rng},
};

fn t(v: &[i32], s: u32, shape: &[usize]) -> Tensor {
    Tensor::from_vec(
        v.iter().map(|&x| Dyadic::new(x, s)).collect(),
        shape.to_vec(),
    )
}
fn close(x: &Tensor, expected: &[f64], tol: f64) {
    assert_eq!(x.data.len(), expected.len());
    for (d, y) in x.data.iter().zip(expected) {
        let a = d.v as f64 / 2f64.powi(d.s as i32);
        assert!((a - y).abs() <= tol, "{a} != {y}");
    }
}
#[test]
fn projected_residual_sums_both_jacobians_and_updates_both_paths() {
    let path = |weights: &[i32]| {
        let mut net = Sequential::new();
        // Q3 parameters represent every update in this fixture exactly.
        net.add(Affine::linear(
            t(weights, 3, &[1, 2]),
            t(&[0], 3, &[1]),
            Precision::Fixed(12),
        ));
        net
    };
    let mut block = Residual::with_projection(path(&[16, -8]), path(&[-8, 24]));
    let x = t(&[2, -1], 0, &[1, 2]);
    close(&block.forward_batch(&x), &[0.], 0.);
    close(&block.backward_batch(&t(&[1], 1, &[1, 1])), &[0.5, 1.], 0.);
    block.update(2);
    // Both paths change by -lr * dy * (x.x + 1).
    close(&block.forward_batch(&x), &[-1.5], 0.);
}

#[test]
fn adaptive_mse_selects_scale_after_subtraction() {
    // Both operands fit Q30 but the first difference (-2.25) does not.
    let scores = t(&[-(5 << 28), 1 << 29], 30, &[1, 2]);
    let targets = t(&[128, 0], 7, &[1, 2]);
    let gradient = mse_gradient(&scores, &targets);
    assert_eq!(gradient.shape, scores.shape);
    close(&gradient, &[-2.25, 0.5], 0.);
}

#[test]
fn reduce_before_rounding() {
    let mut l = Affine::linear(
        t(&[8; 128], 7, &[1, 128]),
        t(&[0], 7, &[1]),
        Precision::Fixed(7),
    );
    close(&l.forward(&t(&[8; 128], 7, &[128]).view()), &[0.5], 0.);
    let mut c = Affine::conv2d(
        t(&[8], 7, &[1, 1, 1, 1]),
        t(&[0], 7, &[1]),
        Precision::Fixed(7),
    );
    let x = t(&[8; 128], 7, &[2, 1, 8, 8]);
    c.forward_batch(&x);
    c.backward_batch(&x);
    c.update(0);
    close(&c.weights(), &[-0.1875], 0.);
}

#[test]
fn shared_scale_convolution_matches_equivalent_wide_fallback() {
    let input_shape = [3, 2, 5, 6];
    let gradient_shape = [3, 3, 3, 5];
    for (scale, magnitude, weight_magnitude, rounding) in [
        (7, 620, 620, None),
        (7, 620, 620, Some(9)),
        (29, i32::MAX, 83, None), // a row needs several i64 partial dots
        (0, i32::MAX, i32::MAX, None), // original saturation fallback
    ] {
        let coefficients = |len, magnitude| {
            std::iter::once(0)
                .chain((1..len).map(|i| {
                    if i % 2 == 0 {
                        magnitude - i
                    } else {
                        i - magnitude
                    }
                }))
                .collect::<Vec<i32>>()
        };
        let weights = t(&coefficients(36, weight_magnitude), scale, &[3, 2, 3, 2]);
        let bias = t(&[2, -3, 11], 11, &[3]);
        let x = t(&coefficients(180, magnitude), scale, &input_shape);
        let upstream = t(&coefficients(135, magnitude), scale, &gradient_shape);
        let run = |input: &Tensor, grad: &Tensor| {
            let mut layer = Affine::conv2d(weights.clone(), bias.clone(), Precision::Adaptive(32))
                .with_momentum(1, 1);
            if let Some(shift) = rounding {
                layer = layer.round_products(shift);
            }
            seed_rng(7477);
            let mut outputs = Vec::new();
            for _ in 0..2 {
                layer.zero_grad();
                let y = layer.forward_batch(input);
                let dx = layer.backward_batch(grad);
                assert_eq!(y.shape, gradient_shape);
                assert_eq!(dx.shape, input_shape);
                layer.update(4);
                outputs.push((y.data, dx.data, layer.weights().data, layer.biases().data));
            }
            (outputs, rng_next())
        };
        let mut mixed_x = x.clone();
        let mut mixed_grad = upstream.clone();
        // A zero at s=30 forces coarser values with magnitude >2 to stay
        // heterogeneous without changing any represented number.
        mixed_x.data[0].s = 30;
        mixed_grad.data[0].s = 30;
        assert_eq!(run(&x, &upstream), run(&mixed_x, &mixed_grad));
    }
}
#[test]
fn softmax_constant_upstream_has_zero_gradient() {
    let mut layer = Softmax::default();
    let p = layer.forward_batch(&t(&[0; 3], 0, &[1, 3]));
    assert_eq!(p.data.iter().map(|d| d.to_f64()).sum::<f64>(), 1.);
    let dx = layer.backward_batch(&t(&[128; 3], 0, &[1, 3]));
    close(&dx, &[0.; 3], 0.);
}

#[test]
fn attention_constant_values_have_zero_query_and_key_gradients() {
    let mut layer = Attention::default();
    let y = layer.forward_batch(&t(&[128; 9], 0, &[1, 3, 3, 1]));
    close(&y, &[128.; 3], 0.);
    let dx = layer.backward_batch(&t(&[128; 3], 0, &[1, 3, 1]));
    assert_eq!(dx.shape, [1, 3, 3, 1]);
    assert!(dx.data[..6].iter().all(|d| d.v == 0), "{:?}", &dx.data[..6]);
}

#[test]
fn softmax_oracle() {
    let x = t(&[0, 1, -1], 0, &[1, 3]);
    let (loss, g) = cross_entropy(&x, &[1]);
    close(&loss, &[0.40760596], 0.00002);
    close(&g, &[0.24472847, -0.33475904, 0.09003057], 0.00002);
}
#[test]
fn low_variance_normalization_cancels_constant_upstream() {
    for (mut layer, shape) in [(Norm::batch(1), [3, 1]), (Norm::layer(3), [1, 3])] {
        layer.forward_batch(&t(&[0, 0, 1], 7, &shape));
        close(&layer.backward_batch(&t(&[64; 3], 0, &shape)), &[0.; 3], 0.);
    }

    seed_rng(1337);
    let mut affine = Affine::linear(
        t(&[8192], 20, &[1, 1]),
        t(&[0], 20, &[1]),
        Precision::Adaptive(32),
    );
    let original = affine.weights();
    let mut norm = Norm::batch(1);
    let y = affine.forward_batch(&t(&[0, 0, 1], 0, &[3, 1]));
    norm.forward_batch(&y);
    let dy = norm.backward_batch(&t(&[64; 3], 0, &[3, 1]));
    affine.backward_batch(&dy);
    affine.update(7);
    assert_eq!(affine.weights().data, original.data);
}

#[test]
fn normalization_oracles() {
    let mut b = Norm::batch(1);
    let x = t(&[-1, 1], 0, &[2, 1]);
    close(&b.forward_batch(&x), &[-1., 1.], 0.00002);
    close(&b.backward_batch(&x), &[0., 0.], 0.00003);
    b.update(1);
    close(&b.forward_batch(&x), &[-0.5, 0.5], 0.00003);
    let mut l = Norm::layer(2);
    close(&l.forward(&t(&[1, 3], 0, &[2]).view()), &[-1., 1.], 0.00002);
}
#[test]
fn attention_and_skip() {
    let mut a = Attention::default();
    let x = t(&[0, 0, 0, 0, 2, 4], 0, &[3, 2, 1]);
    close(&a.forward(&x.view()), &[3., 3.], 0.00001);
    close(
        &a.backward(&t(&[1, 1], 0, &[2, 1]).view()),
        &[0., 0., 0., 0., 1., 1.],
        0.00001,
    );
    let mut branch = Sequential::new();
    branch.add(Gelu::default());
    let mut skip = Residual::new(branch);
    let x = t(&[0, 1], 0, &[2]);
    close(&skip.forward(&x.view()), &[0., 1.84134], 0.005);
    close(
        &skip.backward(&t(&[1, 1], 0, &[2]).view()),
        &[1.5, 2.0833],
        0.005,
    );
}

#[test]
fn shared_scale_and_rounding_boundaries() {
    let mixed = Tensor::from_vec(vec![Dyadic::new(-1, 0), Dyadic::new(1, 30)], vec![2]);
    let b = Block::from_tensor(&mixed, Precision::Adaptive(32));
    assert_eq!(b.shift(), 30);
    assert_eq!(b.values(), &[-(1 << 30), 1]);
    assert_eq!(
        Block::from_tensor(&t(&[0], 0, &[1]), Precision::Adaptive(20)).shift(),
        30
    );
    assert_eq!(
        Block::from_tensor(&t(&[i32::MIN, i32::MAX], 0, &[2]), Precision::Fixed(30)).values(),
        &[i32::MIN, i32::MAX]
    );
    for bad in [t(&[], 0, &[0]), t(&[1], 31, &[1]), t(&[1], u32::MAX, &[1])] {
        assert!(
            std::panic::catch_unwind(|| Block::from_tensor(&bad, Precision::Fixed(1))).is_err()
        );
    }
    let draw = || {
        seed_rng(4242);
        Block::from_tensor(&t(&[-1; 4096], 1, &[4096]), Precision::Fixed(0))
    };
    let a = draw();
    assert_eq!(a.values(), draw().values());
    assert!((-2200..-1900).contains(&a.values().iter().sum::<i32>()));
}

#[test]
fn saturated_reduction_and_gradient_mean() {
    let mut l = Affine::linear(
        t(&[i32::MAX; 64], 0, &[1, 64]),
        t(&[0], 0, &[1]),
        Precision::Fixed(0),
    );
    let x = t(&[i32::MAX; 2112], 0, &[33, 64]);
    assert_eq!(l.forward_batch(&x).data[0].v, i32::MAX);
    l.backward_batch(&t(&[i32::MAX; 33], 0, &[33, 1]));
    l.update(0);
    assert_eq!(l.weights().data[0].v, i32::MIN);
}

#[test]
fn grouped_momentum_survives_zero_grad() {
    let mut l = Affine::linear(
        t(&[0, 0], 20, &[2, 1]),
        t(&[0, 0], 20, &[2]),
        Precision::Adaptive(20),
    )
    .with_momentum(1, 1);
    let x = t(&[1, 1], 0, &[2, 1, 1, 1]);
    l.forward_batch(&x);
    let dx = l.backward_batch(&t(&[4096, 1, 4096, 1], 12, &[2, 2]));
    assert_eq!(dx.shape, x.shape);
    l.update(1);
    assert!(l.velocity()[0].shift() < l.velocity()[1].shift());
    close(&l.weights(), &[-0.5, -1. / 8192.], 0.);
    l.zero_grad();
    l.forward_batch(&x);
    l.backward_batch(&Tensor::zeros(vec![2, 2]));
    l.update(1);
    close(&l.weights(), &[-0.75, -1.5 / 8192.], 0.);
}

#[test]
fn numerical_jacobians() {
    // Independent central differences of a weighted real-valued forward.
    fn oracle(mut m: impl Module, x: Tensor, g: Tensor, f: impl Fn(&[f64]) -> Vec<f64>) {
        let mut v: Vec<_> = x.data.iter().map(|d| d.to_f64()).collect();
        let loss = |z: &[f64]| {
            f(z).iter()
                .zip(&g.data)
                .map(|(y, w)| y * w.to_f64())
                .sum::<f64>()
        };
        close(&m.forward_batch(&x), &f(&v), 0.00001);
        let mut expected = vec![];
        for i in 0..v.len() {
            let a = v[i];
            v[i] = a + 1e-5;
            let hi = loss(&v);
            v[i] = a - 1e-5;
            expected.push((hi - loss(&v)) / 2e-5);
            v[i] = a;
        }
        close(&m.backward_batch(&g), &expected, 0.00002);
    }
    let x = t(&[-1, 2, 4], 1, &[1, 3]);
    let g = t(&[1, -2, 3], 1, &[1, 3]);
    oracle(Softmax::default(), x.clone(), g.clone(), |v| {
        let sum = v.iter().map(|x| x.exp()).sum::<f64>();
        v.iter().map(|x| x.exp() / sum).collect()
    });
    oracle(Norm::layer(3), x.clone(), g.clone(), |v| {
        let mean = v.iter().sum::<f64>() / 3.;
        let variance = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 3.;
        v.iter()
            .map(|x| (x - mean) / (variance + 1e-5).sqrt())
            .collect()
    });
    oracle(Gelu::default(), x, g, |v| {
        v.iter()
            .map(|x| {
                0.5 * x
                    * (1.
                        + ((2. / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
            })
            .collect()
    });
    oracle(
        Attention::default(),
        t(&[1, -2, 3, 1, 2, 4], 1, &[1, 3, 2, 1]),
        t(&[1, -2], 0, &[1, 2, 1]),
        |v| {
            v[..2]
                .iter()
                .map(|q| {
                    let a = (q * v[2]).exp();
                    let b = (q * v[3]).exp();
                    (a * v[4] + b * v[5]) / (a + b)
                })
                .collect()
        },
    );
}

#[test]
#[should_panic]
fn reject_wrong_gradient_shape() {
    let mut b = Norm::batch(2);
    b.forward_batch(&t(&[1, 2], 0, &[1, 2]));
    b.backward_batch(&t(&[1, 2], 0, &[2, 1]));
}

#[test]
fn convolution_overlap_and_signed_mixed_scale() {
    let mut c = Affine::conv2d(
        t(&[1, -1, 2, 0], 1, &[1, 1, 2, 2]),
        t(&[1], 2, &[1]),
        Precision::Adaptive(32),
    );
    let mut x = t(&[1, 2, 3, 4, 5, 6], 0, &[1, 1, 2, 3]);
    x.data[0] = Dyadic::new(1, 1);
    close(&c.forward_batch(&x), &[3.5, 4.75], 0.);
    close(
        &c.backward_batch(&t(&[2, -1], 0, &[1, 1, 1, 2])),
        &[1., -1.5, 0.5, 2., -1., 0.],
        0.,
    );
    c.update(1);
    close(&c.weights(), &[1., -1., -0.5, -2.], 0.);
}

#[test]
fn spatial_batchnorm_running_statistics_and_eval_gradient() {
    let mut b = Norm::batch(2);
    let x = t(&[1, 3, 5, 5], 0, &[1, 2, 1, 2]);
    close(&b.forward_batch(&x), &[-1., 1., 0., 0.], 0.00001);
    b.set_training(false);
    let y = b.forward_batch(&x);
    let sd = (0.875_f64 + 1e-5).sqrt();
    close(&y, &[0.75, 2.75, 4.375 / sd, 4.375 / sd], 0.00002);
    assert_eq!(b.forward_batch(&x).data, y.data);
    close(
        &b.backward_batch(&t(&[1; 4], 0, &[1, 2, 1, 2])),
        &[1., 1., 1. / sd, 1. / sd],
        0.00001,
    );
}

#[test]
fn extreme_logits_keep_finite_loss() {
    let (loss, g) = cross_entropy(&t(&[1000, -1000, 0], 0, &[1, 3]), &[1]);
    close(&loss, &[2000.], 0.);
    close(&g, &[1., -1., 0.], 0.);
}
