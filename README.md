# integers

Experimental Rust library researching neural-network training with **integer-stored dyadic rationals**, rather than only quantized inference.

**Dyadic baseline:** [PR #9](https://github.com/philsupertramp/integers/pull/9) brings this experimental implementation to `master` under [ADR-001](docs/ARCHITECTURE_DECISIONS.md). It replaces the legacy `Scalar`/`Numeric` API and is a breaking change. The API remains experimental.

### Migrating from the legacy API

- Replace generic `Tensor<S>` with `Tensor` storing `Dyadic` values. Pass `TensorView` via `tensor.view()` to layer and model calls.
- Use the non-generic `nn::Module`, `nn::Sequential` and concrete layers. The legacy `RNNCell` and `nn::optim` APIs were removed; `Sequential::update` updates layer parameters.
- Import the non-generic `DatasetBuilder` from `integers::data::dataset_loaders`. Enable `parquet-support` explicitly for Parquet inputs.

The [one-step example](#one-training-step) shows the new training calls. For legacy code, the last pre-refactor `master` commit is [`d15c462`](https://github.com/philsupertramp/integers/tree/d15c46240cb68ac122a45637fbc9418135cf76eb).

## Dyadic arithmetic

`Dyadic { v: i32, s: u32 }` represents `v × 2^(-s)`. For example `Dyadic::new(3, 2)` decodes to 0.75, equivalent to `Dyadic::new(6, 3)`. Larger `s` gives **finer** precision. The `dyadic` module provides `add`, `sub`, `mul`, `div`, `align`, `requantize`, clipping, stochastic rounding and STE helpers; lossy conversions may round or saturate. `Tensor` stores row-major `Vec<Dyadic>` and shape metadata; `view()` borrows a `TensorView`. `to_f64()` is for references/inspection.

## One training step

`Linear::new` takes `(in, out, weight_shift, quant_shift, output_bits)`. This code demonstrates a **single step**:

```rust
use integers::{Dyadic, Tensor, mse_grad};
use integers::nn::{Linear, ReLU, Sequential};

let s = 7u32;
let mut model = Sequential::new();
model.add(Linear::new(2, 4, s, s, 16).with_grad_clip(8192));
model.add(ReLU::new());
model.add(Linear::new(4, 1, s, s, 16));

let x = Tensor::from_vec(
    vec![Dyadic::new(64, s), Dyadic::new(-32, s)], vec![1, 2]
);
let target = Tensor::from_vec(vec![Dyadic::new(64, s)], vec![1, 1]);

model.zero_grad();
let y = model.forward(&x.view());
let g = Tensor::from_vec(mse_grad(&y.data, &target.data), y.shape.clone());
model.backward(&g.view());
model.update(6); // integer shift for learning rate
```

For mini-batches use `forward_batch` / `backward_batch`. The default `Sequential::backward_batch` is for parameter training and does **not** return model-input gradients. To compute those gradients explicitly, use `backward_batch_with_input_grad`; the timed variants follow the same convention (`backward_batch_timed` / `backward_batch_timed_with_input_grad`). Per-sample `backward` still returns full gradients. `set_training(bool)` toggles supported stochastic/batch-dependent layers.

## Repository layout and examples

| Location | Contents |
| --- | --- |
| `src/lib/dyadic.rs` | `Dyadic`, `Tensor`, views, arithmetic, rounding, quantization helpers |
| `src/nn/` | `Module`, `Sequential`, Linear, Conv2D, activations, pooling, dropout, BatchNorm |
| `src/data/` | `Dataset`, shuffle/minibatches; `data::dataset_loaders::DatasetBuilder` |
| `src/lib/quant.rs` and `src/lib/rng.rs` | Preprocessing quantizers and seeded XorShift64 |
| `tests/` | Independent dyadic regressions and public API smoke test |
| `examples/xor.rs`, `examples/iris.rs` | XOR (built-in inputs) and Iris tabular experiment |
| `examples/mnist/main.rs`, `examples/cifar/main.rs` | Dataset-dependent convolutional experiments |
| `examples/cifar100.rs` | [Integer-only CIFAR-100 baseline](docs/CIFAR100.md), no Cargo features required |
| `benches/` | Benchmark experiments |

The dataset loader is **non-generic**, exported as `integers::data::dataset_loaders::{DatasetBuilder, QuantizationMethod, FileFormat}`. For an existing TSV:

```rust
use integers::data::dataset_loaders::{DatasetBuilder, FileFormat, QuantizationMethod};

let ds = DatasetBuilder::new_csv("data/iris_train.tsv")
    .format(FileFormat::TSV)
    .with_features(vec![0, 1, 2, 3])
    .with_label_column(4)
    .with_quantization(QuantizationMethod::MinMax)
    .load()?;
# Ok::<(), integers::data::DataError>(())
```

## Build and validation

Requires a Rust toolchain supporting **edition 2024** (minimum supported version not yet determined). Baseline commands:

```sh
cargo test --locked --lib
cargo test --locked --test dyadic_regression
cargo test --locked --test public_api_smoke
cargo test --locked --doc
cargo check --locked --all-targets
cargo run --example xor
cargo run --release --example iris
# For custom Iris input, supply separate no-header TSV train and test splits:
cargo run --release --example iris -- data/iris_train.tsv data/iris_test.tsv
```

The correctness and feature workflows validate default tests/doctests and all-target compilation under separate configurations. The dedicated `example-runtime.yml` workflow **executes** bundled XOR and Iris training using the checked-in Iris train/test TSV files, and checks that Iris rejects a train-only dataset path. Passing these smoke runs shows that the examples execute, **not** that model convergence, accuracy, or generalization has been independently validated. CI does **not** download MNIST/CIFAR datasets or execute those full training programs.

### Cargo features

The CIFAR-100 example reads the official binary archive's `train.bin` and
`test.bin` directly:

```sh
cargo run --locked --release --example cifar100 -- path/to/train.bin path/to/test.bin
```

See the [CIFAR-100 recipe](docs/CIFAR100.md) for the learning rate, dataset
checksums, and held-out results.

| Feature | Description |
| --- | --- |
| Default / `--no-default-features` | Core dyadic library, plain-text data loaders |
| `parquet-support` | Arrow/Parquet support; enables `mnist_to_parquet` example |
| `image-decode` | PNG/JPEG support; needed with Parquet for the CIFAR-10 example |
| `bench` | Optional Criterion benchmark (`tensor_bench`) |

```sh
cargo check --locked --all-targets --no-default-features
cargo check --locked --all-targets --features parquet-support
cargo check --locked --all-targets --features image-decode
cargo check --locked --all-targets --features bench
cargo check --locked --all-targets --all-features
# The legacy CIFAR-10 example requires both:
cargo run --release --example cifar --features parquet-support,image-decode
```

## Limitations and architectural boundary

**Integer-only training** ([ADR-002](docs/ARCHITECTURE_DECISIONS.md)): `Sequential::new()` enforces a fail-closed integer-only layer allowlist during forward, backward and parameter updates. `Linear`, `Conv2D`, `ReLU`, `MaxPool2D`, `Flatten` and `Dropout` explicitly declare compliant runtime arithmetic. Initialization/preprocessing, diagnostic output and FP reference tests may use floats. The known floating-point runtime paths in `Softmax` and `BatchNorm1D/2D` are excluded by default; opt in with `Sequential::new_experimental_float()` **only for historical float experiments**, not integer-only training. Custom modules require explicit source review/declaration. See [the audited boundary](docs/INTEGER_TRAINING_BOUNDARY.md) and [#26](https://github.com/philsupertramp/integers/issues/26). This is not a complete mathematical correctness or binary-level absence-of-FP proof.

Independent tests cover [dyadic arithmetic](docs/DYADIC_NUMERICS.md) and [layer and gradient behavior](docs/LAYER_VERIFICATION.md). Separate experiments document [held-out dense MNIST](docs/HELD_OUT_EXPERIMENTS.md) and [shallow CNN](docs/MNIST_CNN_EXPERIMENT.md) results. [Deep CNN research](docs/DEEP_CNN_NUMERICAL_RESEARCH.md) records unresolved depth-related failures. The [physical Pi 5 comparison](https://github.com/philsupertramp/integers/issues/56) measured a scoped improvement between two integer implementations on a pinned dense-MNIST workload. The broader Pi 5 study remains open under [#18](https://github.com/philsupertramp/integers/issues/18).

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and [project status](docs/PROJECT_STATUS.md) for validated scope and follow-up work.
