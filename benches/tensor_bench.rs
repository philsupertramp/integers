use criterion::{BatchSize, Criterion, black_box, criterion_group, criterion_main};
use integers::{
    Dyadic, Tensor,
    nn::{Conv2D, Module, ReLU},
};

fn bench_batch_forward(c: &mut Criterion) {
    let mut group = c.benchmark_group("ReLU_Forward_Batch");

    // Create a realistically sized batch for an AI researcher:
    // Batch size 128, each item is a 64x64 feature map (4096 elements)
    // Total elements: 524,288
    let batch_size = 1024;
    let feature_size = 128 * 128;
    let dummy_data = vec![Dyadic { v: 1, s: 0 }; batch_size * feature_size];

    let batch = Tensor {
        data: dummy_data,
        shape: vec![batch_size, 128, 128],
    };

    let mut relu = ReLU::new();

    // TARGET 1: The new View way. Zero-copy iteration!
    group.bench_function("ZeroCopy_TensorView", |b| {
        b.iter(|| {
            let _result: Vec<Tensor> = black_box(&batch)
                .iter()
                .map(|view_row| relu.forward(&view_row))
                .collect();
            black_box(_result);
        })
    });

    // TARGET 2: The batched way.
    group.bench_function("ZeroCopy_Tensor_batched", |b| {
        b.iter(|| {
            // black_box stops the compiler from optimizing our loop away
            let _result: Tensor = relu.forward_batch(black_box(&batch));
            black_box(_result);
        })
    });

    group.finish();
}

fn bench_conv_batch(c: &mut Criterion) {
    let batch_size = 8;
    let input = Tensor::from_vec(
        (0..batch_size * 3 * 32 * 32)
            .map(|index| Dyadic::new((index as i32 % 255) - 127, 7))
            .collect(),
        vec![batch_size, 3, 32, 32],
    );
    let make_conv =
        || integers::rng::with_rng_seed(0xC0_4B_32, || Conv2D::new(3, 16, 3, 3, 32, 32, 7, 7, 31));
    let mut batched = make_conv();
    let mut per_sample = make_conv();
    let mut group = c.benchmark_group("Conv2D_Forward_Batch8_32x32");
    group.throughput(criterion::Throughput::Elements(
        (batch_size * 3 * 32 * 32) as u64,
    ));
    group.bench_function("forward_batch", |b| {
        b.iter(|| black_box(&mut batched).forward_batch(black_box(&input)))
    });
    group.bench_function("forward_per_sample", |b| {
        b.iter(|| {
            black_box(&input)
                .iter()
                .map(|sample| black_box(&mut per_sample).forward(&sample))
                .collect::<Tensor>()
        })
    });
    group.finish();
}

fn bench_conv_training_path(c: &mut Criterion) {
    let make_conv =
        || integers::rng::with_rng_seed(0xC0_4B_32, || Conv2D::new(4, 8, 3, 3, 13, 13, 7, 7, 31));
    let mut group = c.benchmark_group("Conv2D_TrainingPath_4to8_13x13");
    for batch_size in [1, 8, 32] {
        let input = Tensor::from_vec(
            (0..batch_size * 4 * 13 * 13)
                .map(|index| Dyadic::new((index as i32 % 255) - 127, 7))
                .collect(),
            vec![batch_size, 4, 13, 13],
        );
        group.throughput(criterion::Throughput::Elements(batch_size as u64));
        group.bench_function(format!("forward/b{batch_size}"), |b| {
            b.iter_batched(
                || (make_conv(), input.clone()),
                |(mut conv, input)| black_box(conv.forward_batch(black_box(&input))),
                BatchSize::SmallInput,
            )
        });
        group.bench_function(format!("backward/b{batch_size}"), |b| {
            b.iter_batched(
                || {
                    let mut conv = make_conv();
                    let output = conv.forward_batch(&input);
                    let gradient =
                        Tensor::from_vec(vec![Dyadic::new(1, 7); output.data.len()], output.shape);
                    (conv, gradient)
                },
                |(mut conv, gradient)| black_box(conv.backward_batch(black_box(&gradient))),
                BatchSize::SmallInput,
            )
        });
        group.bench_function(format!("update/b{batch_size}"), |b| {
            b.iter_batched(
                || {
                    let mut conv = make_conv();
                    let output = conv.forward_batch(&input);
                    let gradient =
                        Tensor::from_vec(vec![Dyadic::new(1, 7); output.data.len()], output.shape);
                    conv.backward_batch(&gradient);
                    conv
                },
                |mut conv| {
                    conv.update(7);
                    black_box(conv)
                },
                BatchSize::SmallInput,
            )
        });
        let mut step_conv = make_conv();
        let output = step_conv.forward_batch(&input);
        let gradient = Tensor::from_vec(vec![Dyadic::new(1, 7); output.data.len()], output.shape);
        group.bench_function(format!("forward_backward_update/b{batch_size}"), |b| {
            b.iter(|| {
                step_conv.zero_grad();
                black_box(step_conv.forward_batch(black_box(&input)));
                black_box(step_conv.backward_batch(black_box(&gradient)));
                step_conv.update(7);
            })
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_batch_forward,
    bench_conv_batch,
    bench_conv_training_path
);
criterion_main!(benches);
