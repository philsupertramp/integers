//! Opt-in integer training operators. See docs/INTEGER_RESEARCH.md for
//! shapes, rounding, saturation and approximation contracts.
use super::{Module, Sequential, TrainingArithmetic};
use crate::{Dyadic, Tensor, dyadic::TensorView, rng::rng_next};

fn check(x: &Tensor) {
    assert!(!x.shape.is_empty() && !x.data.is_empty());
    assert_eq!(
        x.shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)),
        Some(x.data.len())
    );
    assert!(
        x.data.iter().all(|d| d.s <= 30),
        "research operators require s <= 30"
    );
}

fn batch(x: &TensorView) -> Tensor {
    let mut t = x.to_tensor();
    t.shape.insert(0, 1);
    t
}
fn single(mut x: Tensor) -> Tensor {
    assert_eq!(x.shape.remove(0), 1);
    x
}
macro_rules! common {
    () => {
        fn training_arithmetic(&self) -> TrainingArithmetic {
            TrainingArithmetic::IntegerOnly
        }
        fn name(&self) -> &'static str {
            std::any::type_name::<Self>()
        }
        fn forward(&mut self, x: &TensorView) -> Tensor {
            single(self.forward_batch(&batch(x)))
        }
        fn backward(&mut self, g: &TensorView) -> Tensor {
            single(self.backward_batch(&batch(g)))
        }
    };
}
mod affine;
mod nonlinear;
mod norm;
pub use affine::Affine;
pub use nonlinear::{Attention, Gelu, Softmax, cross_entropy};
pub use norm::Norm;

/// Fixed fractional bits, or choose the finest s <= 30 within a signed bit budget.
#[derive(Clone, Copy, Debug)]
pub enum Precision {
    Fixed(u32),
    Adaptive(u32),
}

/// One scale per block, always i32 storage. Converts to the legacy tensor at module boundaries.
#[derive(Clone, Debug)]
pub struct Block {
    values: Vec<i32>,
    shape: Vec<usize>,
    shift: u32,
}
impl Block {
    fn lift(&self) -> Vec<i128> {
        self.values
            .iter()
            .map(|&v| (v as i128) << (30 - self.shift))
            .collect()
    }
    fn exact(t: &Tensor) -> Option<Self> {
        let shift = t.data.iter().map(|d| d.s).max()?;
        let values = t
            .data
            .iter()
            .map(|d| i32::try_from((d.v as i64) << (shift - d.s)).ok())
            .collect::<Option<_>>()?;
        Some(Self {
            values,
            shape: t.shape.clone(),
            shift,
        })
    }
    pub fn from_tensor(t: &Tensor, p: Precision) -> Self {
        check(t);
        Self::pack(&lift(t), 30, &t.shape, p)
    }
    pub fn shift(&self) -> u32 {
        self.shift
    }
    pub fn values(&self) -> &[i32] {
        &self.values
    }
    pub fn tensor(&self) -> Tensor {
        Tensor::from_vec(
            self.values
                .iter()
                .map(|&v| Dyadic::new(v, self.shift))
                .collect(),
            self.shape.clone(),
        )
    }
    fn pack(a: &[i128], s: u32, shape: &[usize], p: Precision) -> Self {
        let (shift, lo, hi) = match p {
            Precision::Fixed(k) => {
                assert!(k <= 30);
                (k, i32::MIN as i128, i32::MAX as i128)
            }
            Precision::Adaptive(bits) => {
                assert!((2..=32).contains(&bits));
                let hi = (1i128 << (bits - 1)) - 1;
                let peak = a.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
                let limit = (hi as u128) << s;
                let k = (0..=30).rev().find(|k| peak <= limit >> k).unwrap_or(0);
                (k, -hi, hi)
            }
        };
        let values = a
            .iter()
            .map(|&v| {
                let r = if s >= shift {
                    round(v, s - shift)
                } else {
                    v.saturating_mul(1 << (shift - s))
                };
                r.clamp(lo, hi) as i32
            })
            .collect();
        Self {
            values,
            shift,
            shape: shape.to_vec(),
        }
    }
}

// Exact common denominator for any supported dyadic. Products use Q60.
fn lift(x: &Tensor) -> Vec<i128> {
    x.data.iter().map(|d| (d.v as i128) << (30 - d.s)).collect()
}
fn round(v: i128, k: u32) -> i128 {
    assert!(k <= 90);
    let mask = (1i128 << k) - 1;
    let rem = v & mask;
    if rem == 0 {
        return v >> k;
    }
    let mut draw = rng_next() as i128;
    if k > 64 {
        draw |= (rng_next() as i128) << 64
    }
    (v >> k) + i128::from((draw & mask) < rem)
}
fn nearest(x: i128, d: i128) -> i128 {
    let r = x % d;
    x / d
        + if r.abs() >= (d + 1) / 2 {
            x.signum()
        } else {
            0
        }
}
const Q: i128 = 1 << 24;
fn fixed(x: &Tensor) -> Vec<i128> {
    check(x);
    assert!(x.data.len() <= 1 << 26);
    lift(x)
        .into_iter()
        .map(|v| nearest(v, 64).clamp(-32768 * Q, 32768 * Q))
        .collect()
}
fn output(a: &[i128], shape: &[usize]) -> Tensor {
    Block::pack(a, 24, shape, Precision::Adaptive(32)).tensor()
}
fn mul(a: i128, b: i128) -> i128 {
    nearest(a * b, Q)
}

/// Unaveraged squared-error gradient. Select the shared scale *after*
/// subtraction: either operand's scale may lack headroom for the difference.
pub fn mse_gradient(scores: &Tensor, targets: &Tensor) -> Tensor {
    check(scores);
    check(targets);
    assert_eq!(scores.shape, targets.shape);
    let delta: Vec<_> = lift(scores)
        .into_iter()
        .zip(lift(targets))
        .map(|(x, t)| x - t)
        .collect();
    Block::pack(&delta, 30, &scores.shape, Precision::Adaptive(32)).tensor()
}

/// Identity or projected shortcut around an integer Sequential.
pub struct Residual {
    body: Sequential,
    projection: Option<Sequential>,
    profiling: bool,
    profile_ns: Vec<(String, u128)>,
}
impl Residual {
    pub fn new(body: Sequential) -> Self {
        assert!(
            body.layers
                .iter()
                .all(|l| l.training_arithmetic() == TrainingArithmetic::IntegerOnly)
        );
        Self {
            body,
            projection: None,
            profiling: false,
            profile_ns: Vec::new(),
        }
    }
    /// Train both paths on the same input. Their output shapes must match.
    pub fn with_projection(body: Sequential, projection: Sequential) -> Self {
        let mut block = Self::new(body);
        assert!(
            projection
                .layers
                .iter()
                .all(|l| l.training_arithmetic() == TrainingArithmetic::IntegerOnly)
        );
        block.projection = Some(projection);
        block
    }
}
fn sum(a: &Tensor, b: Tensor) -> Tensor {
    check(a);
    check(&b);
    assert_eq!(a.shape, b.shape);
    let v: Vec<_> = lift(a)
        .into_iter()
        .zip(lift(&b))
        .map(|(x, y)| x + y)
        .collect();
    Block::pack(&v, 30, &a.shape, Precision::Adaptive(32)).tensor()
}
impl Module for Residual {
    common!();
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        let mut writer = crate::checkpoint::Writer::default();
        writer.bytes(&self.body.save_training_state()?);
        writer.u64(self.projection.is_some() as u64);
        if let Some(projection) = &self.projection {
            writer.bytes(&projection.save_training_state()?);
        }
        Ok(writer.0)
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = crate::checkpoint::Reader::new(state);
        self.body.load_training_state(reader.blob()?)?;
        let has_projection = reader.u64()? != 0;
        if has_projection != self.projection.is_some() {
            return Err("residual checkpoint projection mismatch".into());
        }
        if let Some(projection) = &mut self.projection {
            projection.load_training_state(reader.blob()?)?;
        }
        reader.finish()
    }
    fn set_profile_enabled(&mut self, enabled: bool) {
        self.profiling = enabled;
        self.profile_ns.clear();
        self.body.set_profile_enabled(enabled);
        if let Some(projection) = &mut self.projection {
            projection.set_profile_enabled(enabled);
        }
    }
    fn take_profile_ns(&mut self) -> Vec<(String, u128)> {
        let mut timings = std::mem::take(&mut self.profile_ns);
        timings.extend(self.body.take_nested_profile_ns("body"));
        if let Some(projection) = &mut self.projection {
            timings.extend(projection.take_nested_profile_ns("projection"));
        }
        timings
    }
    fn forward_batch(&mut self, x: &Tensor) -> Tensor {
        let y = if self.profiling {
            let mut layer_ns = vec![0; self.body.layers.len()];
            let output = self.body.forward_batch_timed(x, &mut layer_ns);
            self.profile_ns.extend(
                self.body
                    .layers
                    .iter()
                    .zip(layer_ns)
                    .enumerate()
                    .map(|(i, (layer, ns))| (format!("body/{}[{i}]/forward", layer.name()), ns)),
            );
            output
        } else {
            self.body.forward_batch(x)
        };
        match &mut self.projection {
            Some(p) if self.profiling => {
                let mut layer_ns = vec![0; p.layers.len()];
                let projected = p.forward_batch_timed(x, &mut layer_ns);
                self.profile_ns
                    .extend(
                        p.layers
                            .iter()
                            .zip(layer_ns)
                            .enumerate()
                            .map(|(i, (layer, ns))| {
                                (format!("projection/{}[{i}]/forward", layer.name()), ns)
                            }),
                    );
                sum(&projected, y)
            }
            Some(p) => sum(&p.forward_batch(x), y),
            None => sum(x, y),
        }
    }
    fn backward_batch(&mut self, g: &Tensor) -> Tensor {
        let dx = if self.profiling {
            let mut layer_ns = vec![0; self.body.layers.len()];
            let input_grad = self
                .body
                .backward_batch_timed_with_input_grad(g, &mut layer_ns);
            self.profile_ns.extend(
                self.body
                    .layers
                    .iter()
                    .zip(layer_ns)
                    .enumerate()
                    .map(|(i, (layer, ns))| (format!("body/{}[{i}]/backward", layer.name()), ns)),
            );
            input_grad
        } else {
            self.body.backward_batch_with_input_grad(g)
        };
        match &mut self.projection {
            Some(p) if self.profiling => {
                let mut layer_ns = vec![0; p.layers.len()];
                let input_grad = p.backward_batch_timed_with_input_grad(g, &mut layer_ns);
                self.profile_ns
                    .extend(
                        p.layers
                            .iter()
                            .zip(layer_ns)
                            .enumerate()
                            .map(|(i, (layer, ns))| {
                                (format!("projection/{}[{i}]/backward", layer.name()), ns)
                            }),
                    );
                sum(&input_grad, dx)
            }
            Some(p) => sum(&p.backward_batch_with_input_grad(g), dx),
            None => sum(g, dx),
        }
    }
    fn update(&mut self, lr: u32) {
        if self.profiling {
            let mut layer_ns = vec![0; self.body.layers.len()];
            self.body.update_timed(lr, &mut layer_ns);
            self.profile_ns.extend(
                self.body
                    .layers
                    .iter()
                    .zip(layer_ns)
                    .enumerate()
                    .map(|(i, (layer, ns))| (format!("body/{}[{i}]/update", layer.name()), ns)),
            );
        } else {
            self.body.update(lr);
        }
        if let Some(p) = &mut self.projection {
            if self.profiling {
                let mut layer_ns = vec![0; p.layers.len()];
                p.update_timed(lr, &mut layer_ns);
                self.profile_ns
                    .extend(
                        p.layers
                            .iter()
                            .zip(layer_ns)
                            .enumerate()
                            .map(|(i, (layer, ns))| {
                                (format!("projection/{}[{i}]/update", layer.name()), ns)
                            }),
                    );
            } else {
                p.update(lr);
            }
        }
    }
    fn zero_grad(&mut self) {
        self.body.zero_grad();
        if let Some(p) = &mut self.projection {
            p.zero_grad();
        }
    }
    fn set_training(&mut self, t: bool) {
        self.body.set_training(t);
        if let Some(p) = &mut self.projection {
            p.set_training(t);
        }
    }
}
