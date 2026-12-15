# Integer training operators (`nn::research`)

Opt-in research implementation inspired by [Shalby et al., §§3 and B](https://arxiv.org/abs/2610.16298).
Base: `master` e6a43ba. Relevant work: #16, #30, #31, #38. Follows ADR-002;
ADR-006 remains open. This is an i32 experiment, not an INT8 paper reproduction.

## Running

```sh
cargo test --locked --test integer_research
cargo run --locked --release --example integer_roadmap
cargo run --locked --release --example integer_roadmap -- data/mnist
```

The [example](../examples/integer_roadmap.rs) runs four paired arms. It uses
`Sequential::new()`, a convolution and BatchNorm, an identity shortcut around
a 1×1 convolution, BatchNorm and GELU, and a dense classifier. `cross_entropy`
takes **logits**, not probabilities. Pass its second return value directly to
`backward_batch`. Call `zero_grad` before accumulating a step, `update` after
backward, and `set_training(false)` for evaluation.

## Numerical contract

- Nonempty, shape-consistent tensors with `s` in 0..=30. The convention remains
  `v × 2^-s`. `Block` stores one shift and i32 values. Affine parameters require
  lossless alignment to the finest supplied scale. Cached inputs use shared
  storage when exact, otherwise keep individual scales. Module boundaries use
  ordinary `Tensor`. No peak memory or performance reduction is assumed.
- `Affine::linear` flattens each sample, weights `[out,in]`. `Affine::conv2d`
  uses `[N,C,H,W]`, `[out,in,kh,kw]`, stride one, valid spatial extent.
  Supply a bias vector `[out]`. Use per-sample calls without N. The dense
  backward restores the input shape. The legacy MaxPool returns flat samples;
  reshape those explicitly before another spatial layer.
- `Precision::Fixed(s)` saturates to i32; `Adaptive(bits)` uses the finest
  common shift fitting the symmetric signed range with that bit budget,
  capped at 30 (including all-zero blocks). Values too large at s=0 saturate.
  Forward outputs and propagated gradients have independent scale selections.
  Affine products are exact Q60 with saturating i128 reductions. The optional
  `round_products(s)` control rounds before adding. It does not duplicate
  every clipping policy or RNG call of the historical backend.
- Block compaction and parameter step right shifts use signed stochastic
  rounding on the seeded thread RNG, consuming draws only for inexact shifts.
  Quantization and saturation use an identity straight-through derivative.
  Affine weight gradients sum over spatial positions and samples. Updates
  divide by accumulated sample count (nearest, ties away from zero), then
  optionally apply `v = (num / 2^shift) v + g` with `with_momentum(num,shift)`.
  Each output's velocity is compacted separately using the chosen precision.
  `zero_grad` preserves velocities. Learning rate is `2^-lr_shift`, shift
  0..=30; parameters keep their initialization scale, so use enough fractional
  bits. Steps saturate to i32.
- Nonlinear and normalization inputs and upstream gradients use nearest Q24,
  bounded to ±32768 and at most 2^26 elements. `Norm::batch(C)` reduces over
  N and all spatial positions per channel. Population statistics use an
  integer square root with epsilon approximately 1e-5; running mean/variance
  start at 0/1 and receive 1/8 new weight per training batch. Evaluation freezes
  those statistics. `Norm::layer(D)` reduces over the final dimension. Both
  train Q20 gain and offset with SGD and differentiate through normalization.
- `Softmax` differentiates the full last-axis Jacobian. Q24 probabilities
  are differences of rounded cumulative sums, preserving exact unit mass
  and zero derivatives for constant upstream gradients. `cross_entropy` returns
  per-sample losses and unaveraged `p − one_hot` gradients for `[N,classes]`;
  stable log-sum-exp uses range reduction and an odd-power series. Exponentials
  use repeated squaring with Q48 intermediates and discard tails beyond 32.
  `Gelu` uses the tanh approximation, asymptotic outside ±8. Backward targets
  the smooth functions, not derivatives of rounding steps.
- `Attention` takes already projected `[N,3,T,D]` Q/K/V and returns `[N,T,D]`.
  It computes unmasked single-head `softmax(Q Kᵀ / √D) V` and all three input
  derivatives. The attention matrix is limited to 2^26 elements. `Residual`
  adds a shape-preserving integer branch to its input and adds the skip
  gradient during backward.

## Smoke evidence

Historical smoke results before the probability rounding fix.
Local x86_64 i9-13900HX, rustc 1.95.0, release profile, seed 4242, same
initial weights across arms, 100 steps, momentum 1/2, learning rate 1/32.
Iris uses the bundled TSV files (130 train, 20 evaluation), features divided
by eight, full batches. MNIST uses the [training IDX files](../data/mnist/README.md)
only, normalized by the repository loader, 4×4 tile averages to 7×7, records
0..512 for training in cyclic batches of 32 and 512..640 for validation.
Training image/label SHA-256:
`ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db`,
`65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5`.

| Affine precision | Product rounding | Iris correct | MNIST validation correct |
|---|---|---:|---:|
| Fixed(7) | early Q7 | 17/20 | 94/128 |
| Fixed(7) | after reduction | 17/20 | 95/128 |
| Adaptive(32) | early Q7 | 18/20 | 95/128 |
| Adaptive(32) | after reduction | 17/20 | 94/128 |

These are execution checks with small splits. The scale option changes velocity
precision as well as activations and input gradients. There is no matched FP32
training comparison here. The [16/20-layer study](DEEP_CNN_NUMERICAL_RESEARCH.md),
full-dataset accuracy and Raspberry Pi benchmarks are separate experiments.
