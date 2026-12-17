//! Independent scalar FP32 counterparts of the integer CNN experiments.
//! No dyadic forward/backward/update helpers are called. Only initialization
//! copies decoded integer parameters, before either backend begins training.
use integers::dyadic::Dyadic;
use integers::dyadic::{Tensor, TensorView};
use integers::nn::{Conv2D, Flatten, Linear, MaxPool2D, ReLU, Sequential};
use integers::nn::{
    Module, TrainingArithmetic,
    research::{Affine, Norm, Precision, Residual},
};
use integers::rng::seed_rng;

const SHIFT: u32 = 7;
const BITS: u32 = 31;
pub const ADAPTIVE_BITS: u32 = 32;
const GRAD_CLIP: i32 = 8192;
const MOM_SHIFT: u32 = 1;

fn decode(x: Dyadic) -> f32 {
    (x.v as f32) * 2f32.powi(-(x.s as i32))
}

struct Parameters {
    weights: Vec<f32>,
    bias: Vec<f32>,
    grad_weights: Vec<f32>,
    grad_bias: Vec<f32>,
    velocity_weights: Vec<f32>,
    velocity_bias: Vec<f32>,
    max_grad: f32,
}
impl Parameters {
    fn new(weights: &[Dyadic], bias: &[Dyadic]) -> Self {
        let weights: Vec<_> = weights.iter().copied().map(decode).collect();
        let bias: Vec<_> = bias.iter().copied().map(decode).collect();
        Self {
            grad_weights: vec![0.0; weights.len()],
            grad_bias: vec![0.0; bias.len()],
            velocity_weights: vec![0.0; weights.len()],
            velocity_bias: vec![0.0; bias.len()],
            max_grad: GRAD_CLIP as f32 * 2f32.powi(-(SHIFT as i32)),
            weights,
            bias,
        }
    }
    fn zero_grad(&mut self) {
        self.grad_weights.fill(0.0);
        self.grad_bias.fill(0.0);
    }
    fn update(&mut self, lr_shift: u32, samples: usize) {
        assert!(samples > 0, "cannot update FP32 without samples");
        let scale = 1.0 / samples as f32;
        let momentum = 2f32.powi(-(MOM_SHIFT as i32));
        let lr = 2f32.powi(-(lr_shift as i32));
        for i in 0..self.weights.len() {
            self.velocity_weights[i] =
                momentum * self.velocity_weights[i] + scale * self.grad_weights[i];
            self.weights[i] -= lr * self.velocity_weights[i];
        }
        for i in 0..self.bias.len() {
            self.velocity_bias[i] = momentum * self.velocity_bias[i] + scale * self.grad_bias[i];
            self.bias[i] -= lr * self.velocity_bias[i];
        }
    }
    fn nonfinite(&self) -> usize {
        self.weights
            .iter()
            .chain(self.bias.iter())
            .chain(self.velocity_weights.iter())
            .chain(self.velocity_bias.iter())
            .filter(|v| !v.is_finite())
            .count()
    }
}

struct Convolution {
    cin: usize,
    cout: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    params: Parameters,
}
impl Convolution {
    fn from_integer(src: &Conv2D) -> Self {
        Self {
            cin: src.in_channels,
            cout: src.out_channels,
            h: src.in_h,
            w: src.in_w,
            kh: src.kernel_h,
            kw: src.kernel_w,
            params: Parameters::new(&src.kernels.data, &src.biases.data),
        }
    }
    fn out_h(&self) -> usize {
        self.h - self.kh + 1
    }
    fn out_w(&self) -> usize {
        self.w - self.kw + 1
    }
    fn kernel_index(&self, oc: usize, ic: usize, y: usize, x: usize) -> usize {
        ((oc * self.cin + ic) * self.kh + y) * self.kw + x
    }
    fn input_index(&self, ic: usize, y: usize, x: usize) -> usize {
        (ic * self.h + y) * self.w + x
    }
    fn output_index(&self, oc: usize, y: usize, x: usize) -> usize {
        (oc * self.out_h() + y) * self.out_w() + x
    }
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cin * self.h * self.w, "FP32 conv input shape");
        let mut y = vec![0.0; self.cout * self.out_h() * self.out_w()];
        for oc in 0..self.cout {
            for oh in 0..self.out_h() {
                for ow in 0..self.out_w() {
                    let mut sum = self.params.bias[oc];
                    for ic in 0..self.cin {
                        for kh in 0..self.kh {
                            for kw in 0..self.kw {
                                sum += x[self.input_index(ic, oh + kh, ow + kw)]
                                    * self.params.weights[self.kernel_index(oc, ic, kh, kw)];
                            }
                        }
                    }
                    y[self.output_index(oc, oh, ow)] = sum;
                }
            }
        }
        y
    }
    fn backward(&mut self, input: &[f32], grad: &[f32]) -> Vec<f32> {
        assert_eq!(
            grad.len(),
            self.cout * self.out_h() * self.out_w(),
            "FP32 conv gradient shape"
        );
        let mut dx = vec![0.0; input.len()];
        let max_grad = self.params.max_grad;
        for oc in 0..self.cout {
            for oh in 0..self.out_h() {
                for ow in 0..self.out_w() {
                    let g = grad[self.output_index(oc, oh, ow)].clamp(-max_grad, max_grad);
                    self.params.grad_bias[oc] += g;
                    for ic in 0..self.cin {
                        for kh in 0..self.kh {
                            for kw in 0..self.kw {
                                let wi = self.kernel_index(oc, ic, kh, kw);
                                let ii = self.input_index(ic, oh + kh, ow + kw);
                                self.params.grad_weights[wi] += g * input[ii];
                                dx[ii] += g * self.params.weights[wi];
                            }
                        }
                    }
                }
            }
        }
        dx
    }
}

struct Dense {
    input: usize,
    output: usize,
    params: Parameters,
}
impl Dense {
    fn from_integer(src: &Linear) -> Self {
        Self {
            input: src.in_features,
            output: src.out_features,
            params: Parameters::new(&src.weights.data, &src.biases.data),
        }
    }
    fn forward(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.input, "FP32 dense input shape");
        let mut output = self.params.bias.clone();
        for j in 0..self.output {
            for (i, &value) in input.iter().enumerate().take(self.input) {
                output[j] += value * self.params.weights[j * self.input + i];
            }
        }
        output
    }
    fn backward(&mut self, input: &[f32], grad: &[f32]) -> Vec<f32> {
        assert_eq!(grad.len(), self.output, "FP32 dense gradient shape");
        let mut dx = vec![0.0; self.input];
        let max_grad = self.params.max_grad;
        for (j, &grad_j) in grad.iter().enumerate().take(self.output) {
            let g = grad_j.clamp(-max_grad, max_grad);
            self.params.grad_bias[j] += g;
            for i in 0..self.input {
                let wi = j * self.input + i;
                self.params.grad_weights[wi] += g * input[i];
                dx[i] += g * self.params.weights[wi];
            }
        }
        dx
    }
}

struct Pool {
    channels: usize,
    h: usize,
    w: usize,
    kernel: usize,
    stride: usize,
    winners: Vec<usize>,
}
impl Pool {
    fn new(channels: usize, h: usize, w: usize, kernel: usize, stride: usize) -> Self {
        Self {
            channels,
            h,
            w,
            kernel,
            stride,
            winners: Vec::new(),
        }
    }
    fn output_dims(&self) -> (usize, usize) {
        (
            (self.h - self.kernel) / self.stride + 1,
            (self.w - self.kernel) / self.stride + 1,
        )
    }
    fn forward(&mut self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.channels * self.h * self.w);
        self.winners.clear();
        let (oh, ow) = self.output_dims();
        let mut out = Vec::with_capacity(self.channels * oh * ow);
        for c in 0..self.channels {
            for y in 0..oh {
                for x in 0..ow {
                    let mut winner = (c * self.h + y * self.stride) * self.w + x * self.stride;
                    for ky in 0..self.kernel {
                        for kx in 0..self.kernel {
                            let at =
                                (c * self.h + y * self.stride + ky) * self.w + x * self.stride + kx;
                            // A strict comparison guarantees first-index tie routing.
                            if input[at] > input[winner] {
                                winner = at;
                            }
                        }
                    }
                    self.winners.push(winner);
                    out.push(input[winner]);
                }
            }
        }
        out
    }
    fn backward(&self, grad: &[f32]) -> Vec<f32> {
        assert_eq!(grad.len(), self.winners.len(), "FP32 pool gradient shape");
        let mut dx = vec![0.0; self.channels * self.h * self.w];
        for (&winner, &g) in self.winners.iter().zip(grad) {
            dx[winner] += g;
        }
        dx
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Treatment {
    #[default]
    Plain,
    BatchNorm,
    Residual,
    CrossEntropy,
    Combined,
}
impl Treatment {
    pub fn parse(name: &str) -> Self {
        match name {
            "plain" => Self::Plain,
            "bn" => Self::BatchNorm,
            "residual" => Self::Residual,
            "ce" => Self::CrossEntropy,
            "combined" => Self::Combined,
            _ => panic!("expected plain, bn, residual, ce or combined"),
        }
    }
    pub fn ce(self) -> bool {
        matches!(self, Self::CrossEntropy | Self::Combined)
    }
    fn bn(self) -> bool {
        matches!(self, Self::BatchNorm | Self::Combined)
    }
    fn residual(self) -> bool {
        matches!(self, Self::Residual | Self::Combined)
    }
}

type Rows = Vec<Vec<f32>>;

fn decode_batch(batch: &Tensor) -> Rows {
    batch
        .iter()
        .map(|row| row.data.iter().copied().map(decode).collect())
        .collect()
}

pub fn predict_class(scores: &[f32]) -> usize {
    // Match integer argmax: the last maximum wins a tie.
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] >= scores[best] {
            best = i;
        }
    }
    best
}

// Independent FP32 population statistics over N,H,W. Train gamma/beta
// by SGD (without momentum), just like research::Norm.
struct BatchNorm {
    channels: Vec<Channel>,
    normalized: Rows,
}
struct Channel {
    mean: f32,
    var: f32,
    inv: f32,
    gamma: f32,
    beta: f32,
    dg: f32,
    db: f32,
}
impl BatchNorm {
    fn new(n: usize) -> Self {
        Self {
            channels: (0..n)
                .map(|_| Channel {
                    mean: 0.,
                    var: 1.,
                    inv: 1.,
                    gamma: 1.,
                    beta: 0.,
                    dg: 0.,
                    db: 0.,
                })
                .collect(),
            normalized: vec![],
        }
    }
    fn forward(&mut self, rows: &mut Rows, train: bool) {
        let area = rows[0].len() / self.channels.len();
        let count = (area * rows.len()) as f32;
        if train {
            self.normalized.clone_from(rows)
        }
        for (c, ch) in self.channels.iter_mut().enumerate() {
            let range = c * area..(c + 1) * area;
            let (mean, var) = if train {
                let values = rows.iter().flat_map(|x| x[range.clone()].iter().copied());
                let m = values.clone().sum::<f32>() / count;
                let v = values.map(|a| (a - m).powi(2)).sum::<f32>() / count;
                ch.mean += (m - ch.mean) / 8.;
                ch.var += (v - ch.var) / 8.;
                (m, v)
            } else {
                (ch.mean, ch.var)
            };
            ch.inv = 1. / (var + 1e-5).sqrt();
            for (n, row) in rows.iter_mut().enumerate() {
                for j in range.clone() {
                    let z = (row[j] - mean) * ch.inv;
                    if train {
                        self.normalized[n][j] = z
                    }
                    row[j] = ch.gamma * z + ch.beta;
                }
            }
        }
    }
    fn backward(&mut self, grad: &mut Rows) {
        let area = grad[0].len() / self.channels.len();
        let count = (area * grad.len()) as f32;
        for (c, ch) in self.channels.iter_mut().enumerate() {
            let range = c * area..(c + 1) * area;
            let (mut dg, mut db) = (0., 0.);
            for (g, z) in grad.iter().zip(&self.normalized) {
                for j in range.clone() {
                    dg += g[j] * z[j];
                    db += g[j]
                }
            }
            ch.dg += dg;
            ch.db += db;
            for (g, z) in grad.iter_mut().zip(&self.normalized) {
                for j in range.clone() {
                    g[j] = ch.gamma * ch.inv * (g[j] - (db + z[j] * dg) / count)
                }
            }
        }
    }
    fn update(&mut self, lr: u32, n: usize) {
        let step = 2f32.powi(-(lr as i32)) / n as f32;
        for c in &mut self.channels {
            c.gamma -= step * c.dg;
            c.beta -= step * c.db
        }
    }
}

fn add_skip(rows: &mut Rows, skip: Rows) {
    assert_eq!(rows.len(), skip.len());
    for (x, y) in rows.iter_mut().zip(skip) {
        assert_eq!(x.len(), y.len());
        for (v, w) in x.iter_mut().zip(y) {
            *v += w
        }
    }
}

#[derive(Clone, Copy)]
struct Pad2D {
    channels: usize,
    side: usize,
}

impl Pad2D {
    fn embed<T: Copy>(self, input: &[T], zero: T) -> Vec<T> {
        let padded = self.side + 2;
        assert_eq!(input.len(), self.channels * self.side * self.side);
        let mut output = vec![zero; self.channels * padded * padded];
        for (src, dst) in input
            .chunks_exact(self.side * self.side)
            .zip(output.chunks_exact_mut(padded * padded))
        {
            for (row, inner) in src
                .chunks_exact(self.side)
                .zip(dst.chunks_exact_mut(padded).skip(1))
            {
                inner[1..padded - 1].copy_from_slice(row);
            }
        }
        output
    }

    fn crop<T: Copy>(self, grad: &[T]) -> Vec<T> {
        let padded = self.side + 2;
        assert_eq!(grad.len(), self.channels * padded * padded);
        let mut output = Vec::with_capacity(self.channels * self.side * self.side);
        for channel in grad.chunks_exact(padded * padded) {
            for row in channel.chunks_exact(padded).skip(1).take(self.side) {
                output.extend_from_slice(&row[1..padded - 1]);
            }
        }
        output
    }
}

impl Module for Pad2D {
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        if state.is_empty() {
            Ok(())
        } else {
            Err("padding checkpoint must be empty".into())
        }
    }
    fn training_arithmetic(&self) -> TrainingArithmetic {
        TrainingArithmetic::IntegerOnly
    }

    fn name(&self) -> &'static str {
        "ZeroPad2D"
    }

    fn forward(&mut self, input: &TensorView) -> Tensor {
        assert_eq!(input.shape, [self.channels, self.side, self.side]);
        let padded = self.side + 2;
        Tensor::from_vec(
            self.embed(input.data, Dyadic::new(0, 0)),
            vec![self.channels, padded, padded],
        )
    }

    fn backward(&mut self, grad: &TensorView) -> Tensor {
        assert_eq!(grad.shape, [self.channels, self.side + 2, self.side + 2]);
        Tensor::from_vec(
            self.crop(grad.data),
            vec![self.channels, self.side, self.side],
        )
    }

    fn update(&mut self, _: u32) {}
    fn zero_grad(&mut self) {}
}

// Sampling before BatchNorm implements stride two on the preceding convolution.
struct Stride2(usize);
impl Module for Stride2 {
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        if state.is_empty() {
            Ok(())
        } else {
            Err("stride checkpoint must be empty".into())
        }
    }
    fn training_arithmetic(&self) -> TrainingArithmetic {
        TrainingArithmetic::IntegerOnly
    }
    fn name(&self) -> &'static str {
        "Stride2"
    }
    fn forward(&mut self, x: &TensorView) -> Tensor {
        let s = self.0;
        assert_eq!(x.shape, [x.shape[0], s, s]);
        let data = x
            .data
            .chunks_exact(s)
            .step_by(2)
            .flat_map(|row| row.iter().step_by(2).copied())
            .collect();
        Tensor::from_vec(data, vec![x.shape[0], s / 2, s / 2])
    }
    fn backward(&mut self, g: &TensorView) -> Tensor {
        let s = self.0;
        assert_eq!(g.shape, [g.shape[0], s / 2, s / 2]);
        let mut dx = vec![Dyadic::new(0, 0); g.data.len() * 4];
        for (dst, src) in dx.chunks_exact_mut(2 * s).zip(g.data.chunks_exact(s / 2)) {
            for (slot, &v) in dst.iter_mut().step_by(2).zip(src) {
                *slot = v;
            }
        }
        Tensor::from_vec(dx, vec![g.shape[0], s, s])
    }
    fn update(&mut self, _: u32) {}
    fn zero_grad(&mut self) {}
}

struct GlobalMean8;
impl GlobalMean8 {
    // Sum at Q30, then divide by 64 by interpreting the sum at Q36.
    // Round once, nearest with ties away from zero, at the finest fitting scale.
    fn divide64(values: &[Dyadic]) -> Dyadic {
        let sum: i128 = values.iter().map(|d| i128::from(d.v) << (30 - d.s)).sum();
        let mut shift = 6;
        loop {
            let v = sum.signum() * ((sum.abs() + (1i128 << (shift - 1))) >> shift);
            if let Ok(v) = i32::try_from(v) {
                return Dyadic::new(v, 36 - shift);
            }
            shift += 1;
        }
    }
}
impl Module for GlobalMean8 {
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        if state.is_empty() {
            Ok(())
        } else {
            Err("global-mean checkpoint must be empty".into())
        }
    }
    fn training_arithmetic(&self) -> TrainingArithmetic {
        TrainingArithmetic::IntegerOnly
    }
    fn name(&self) -> &'static str {
        "GlobalMean8"
    }
    fn forward(&mut self, x: &TensorView) -> Tensor {
        assert_eq!(x.shape, [x.shape[0], 8, 8]);
        Tensor::from_vec(
            x.data
                .as_chunks::<64>()
                .0
                .iter()
                .map(|c| Self::divide64(c))
                .collect(),
            vec![x.shape[0]],
        )
    }
    fn backward(&mut self, g: &TensorView) -> Tensor {
        assert_eq!(g.shape.len(), 1);
        Tensor::from_vec(
            g.data
                .iter()
                .flat_map(|v| [Self::divide64(std::slice::from_ref(v)); 64])
                .collect(),
            vec![g.shape[0], 8, 8],
        )
    }
    fn update(&mut self, _: u32) {}
    fn zero_grad(&mut self) {}
}

enum Op {
    Projection(Box<CnnFp32>),
    Stride2(usize),
    GlobalMean8,
    BeginSkip,
    EndSkip,
    Norm(BatchNorm),
    Conv(Convolution),
    Relu,
    Pool(Pool),
    Pad(Pad2D),
    Flatten,
    Linear(Dense),
}
pub struct CnnFp32 {
    ops: Vec<Op>,
    inputs: Vec<Rows>,
    input_features: usize,
    classes: usize,
}
impl CnnFp32 {
    pub fn save_training_state(&self) -> Result<Vec<u8>, String> {
        let mut writer = integers::checkpoint::Writer::default();
        writer.u64(self.ops.len() as u64);
        for op in &self.ops {
            match op {
                Op::Projection(model) => {
                    writer.u32(0);
                    writer.bytes(&model.save_training_state()?);
                }
                Op::Norm(norm) => {
                    writer.u32(1);
                    writer.u64(norm.channels.len() as u64);
                    for c in &norm.channels {
                        for value in [c.mean, c.var, c.gamma, c.beta] {
                            writer.f32(value);
                        }
                    }
                }
                Op::Conv(conv) => {
                    writer.u32(2);
                    save_parameters(&conv.params, &mut writer);
                }
                Op::Linear(linear) => {
                    writer.u32(3);
                    save_parameters(&linear.params, &mut writer);
                }
                Op::BeginSkip => writer.u32(4),
                Op::EndSkip => writer.u32(5),
                Op::Relu => writer.u32(6),
                Op::Pool(_) => writer.u32(7),
                Op::Pad(_) => writer.u32(8),
                Op::Stride2(_) => writer.u32(9),
                Op::GlobalMean8 => writer.u32(10),
                Op::Flatten => writer.u32(11),
            }
        }
        Ok(writer.0)
    }

    pub fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = integers::checkpoint::Reader::new(state);
        reader.expect_len(self.ops.len())?;
        for op in &mut self.ops {
            let tag = reader.u32()?;
            match (op, tag) {
                (Op::Projection(model), 0) => model.load_training_state(reader.blob()?)?,
                (Op::Norm(norm), 1) => {
                    reader.expect_len(norm.channels.len())?;
                    for c in &mut norm.channels {
                        c.mean = reader.f32()?;
                        c.var = reader.f32()?;
                        c.gamma = reader.f32()?;
                        c.beta = reader.f32()?;
                    }
                }
                (Op::Conv(conv), 2) => load_parameters(&mut conv.params, &mut reader)?,
                (Op::Linear(linear), 3) => load_parameters(&mut linear.params, &mut reader)?,
                (Op::BeginSkip, 4)
                | (Op::EndSkip, 5)
                | (Op::Relu, 6)
                | (Op::Pool(_), 7)
                | (Op::Pad(_), 8)
                | (Op::Stride2(_), 9)
                | (Op::GlobalMean8, 10)
                | (Op::Flatten, 11) => {}
                _ => {
                    return Err(format!(
                        "FP32 checkpoint architecture mismatch at op tag {tag}"
                    ));
                }
            }
        }
        reader.finish()
    }

    pub fn cifar_predictions(&mut self, input: &Tensor, mirrored: Option<&Tensor>) -> Vec<usize> {
        let mut logits = self.forward_rows(decode_batch(input), false);
        if let Some(mirrored) = mirrored {
            let reflected = self.forward_rows(decode_batch(mirrored), false);
            add_skip(&mut logits, reflected);
        }
        logits.iter().map(|row| predict_class(row)).collect()
    }

    pub fn train_cifar_batch(
        &mut self,
        input: &Tensor,
        labels: &[usize],
        lr_shift: u32,
    ) -> (usize, f64) {
        assert_eq!(input.shape[0], labels.len());
        self.zero_grad();
        let logits = self.forward_rows(decode_batch(input), true);
        let mut correct = 0;
        let mut loss = 0.0;
        let targets = logits
            .iter()
            .zip(labels)
            .map(|(scores, &label)| {
                let pred = predict_class(scores);
                correct += usize::from(pred == label);
                let max = scores[pred];
                let normalizer: f32 = scores.iter().map(|x| (x - max).exp()).sum();
                loss += f64::from(max - scores[label] + normalizer.ln());
                let mut target = vec![0.0; self.classes];
                target[label] = 1.0;
                target
            })
            .collect::<Vec<_>>();
        assert!(loss.is_finite(), "FP32 cross-entropy became nonfinite");
        self.backward_rows(&logits, &targets, true);
        self.update(lr_shift, labels.len());
        (correct, loss)
    }

    pub fn forward(&mut self, input: &[f32]) -> Vec<f32> {
        self.forward_rows(vec![input.to_vec()], false)
            .pop()
            .unwrap()
    }
    fn forward_rows(&mut self, mut current: Rows, training: bool) -> Rows {
        assert!(current.iter().all(|row| row.len() == self.input_features));
        self.inputs.clear();
        let mut skip = None;
        for op in &mut self.ops {
            if training {
                self.inputs.push(current.clone())
            }
            match op {
                Op::Projection(p) => skip = Some(p.forward_rows(current.clone(), training)),
                Op::Stride2(s) => {
                    let s = *s;
                    for row in &mut current {
                        *row = (0..row.len() / 4)
                            .map(|i| row[i / (s / 2) * 2 * s + i % (s / 2) * 2])
                            .collect();
                    }
                }
                Op::GlobalMean8 => {
                    for row in &mut current {
                        *row = row
                            .as_chunks::<64>()
                            .0
                            .iter()
                            .map(|c| c.iter().sum::<f32>() / 64.)
                            .collect();
                    }
                }
                Op::BeginSkip => skip = Some(current.clone()),
                Op::EndSkip => add_skip(&mut current, skip.take().unwrap()),
                Op::Norm(n) => n.forward(&mut current, training),
                Op::Conv(layer) => {
                    for x in &mut current {
                        *x = layer.forward(x)
                    }
                }
                Op::Relu => {
                    for v in current.iter_mut().flatten() {
                        *v = v.max(0.)
                    }
                }
                Op::Pool(layer) => {
                    for x in &mut current {
                        *x = layer.forward(x)
                    }
                }
                Op::Pad(layer) => {
                    for x in &mut current {
                        *x = layer.embed(x, 0.0);
                    }
                }
                Op::Flatten => {}
                Op::Linear(layer) => {
                    for x in &mut current {
                        *x = layer.forward(x)
                    }
                }
            }
        }
        assert!(current.iter().all(|row| row.len() == self.classes));
        current
    }
    pub fn accumulate(&mut self, input: &[f32], target: &[f32]) -> usize {
        assert_eq!(target.len(), self.classes, "one-hot target shape");
        self.accumulate_batch(vec![input.to_vec()], &[target.to_vec()], false)[0]
    }
    pub fn accumulate_batch(&mut self, x: Rows, targets: &[Vec<f32>], ce: bool) -> Vec<usize> {
        let scores = self.forward_rows(x, true);
        self.backward_rows(&scores, targets, ce).0
    }
    fn backward_rows(
        &mut self,
        scores: &Rows,
        targets: &[Vec<f32>],
        ce: bool,
    ) -> (Vec<usize>, Rows) {
        assert_eq!(scores.len(), targets.len());
        let mut grad = scores.clone();
        let mut predictions = vec![];
        for (g, t) in grad.iter_mut().zip(targets) {
            assert_eq!(g.len(), t.len());
            let best = predict_class(g);
            predictions.push(best);
            if ce {
                let max = g[best];
                for v in &mut *g {
                    *v = (*v - max).exp()
                }
                let sum = g.iter().sum::<f32>();
                for (v, &label) in g.iter_mut().zip(t) {
                    *v = *v / sum - f32::from(label > 0.)
                }
            } else {
                for (v, y) in g.iter_mut().zip(t) {
                    *v -= y
                }
            }
        }
        (predictions, self.propagate(grad))
    }
    fn propagate(&mut self, mut grad: Rows) -> Rows {
        let mut skip = None;
        for (op, inputs) in self.ops.iter_mut().zip(&self.inputs).rev() {
            match op {
                Op::Projection(p) => add_skip(&mut grad, p.propagate(skip.take().unwrap())),
                Op::EndSkip => skip = Some(grad.clone()),
                Op::BeginSkip => add_skip(&mut grad, skip.take().unwrap()),
                Op::Norm(n) => n.backward(&mut grad),
                Op::Flatten => {}
                _ => {
                    for (x, g) in inputs.iter().zip(&mut grad) {
                        match op {
                            Op::Stride2(s) => {
                                let s = *s;
                                let mut dx = vec![0.; x.len()];
                                for (i, &v) in g.iter().enumerate() {
                                    dx[i / (s / 2) * 2 * s + i % (s / 2) * 2] = v;
                                }
                                *g = dx;
                            }
                            Op::GlobalMean8 => *g = g.iter().flat_map(|v| [v / 64.; 64]).collect(),
                            Op::Conv(layer) => *g = layer.backward(x, g),
                            Op::Linear(layer) => *g = layer.backward(x, g),
                            Op::Relu => {
                                for (v, &a) in g.iter_mut().zip(x) {
                                    if a <= 0. {
                                        *v = 0.
                                    }
                                }
                            }
                            Op::Pool(layer) => {
                                // Restore this sample's winners, not the last sample's.
                                if inputs.len() > 1 {
                                    layer.forward(x);
                                }
                                *g = layer.backward(g);
                            }
                            Op::Pad(layer) => *g = layer.crop(g),
                            _ => unreachable!(),
                        }
                    }
                }
            }
        }
        assert!(grad.iter().all(|row| row.len() == self.input_features));
        grad
    }
    pub fn zero_grad(&mut self) {
        for op in &mut self.ops {
            match op {
                Op::Conv(c) => c.params.zero_grad(),
                Op::Projection(p) => p.zero_grad(),
                Op::Linear(c) => c.params.zero_grad(),
                Op::Norm(n) => {
                    for c in &mut n.channels {
                        c.dg = 0.;
                        c.db = 0.
                    }
                }
                _ => {}
            }
        }
    }
    pub fn update(&mut self, lr_shift: u32, samples: usize) {
        for op in &mut self.ops {
            match op {
                Op::Conv(c) => c.params.update(lr_shift, samples),
                Op::Projection(p) => p.update(lr_shift, samples),
                Op::Linear(c) => c.params.update(lr_shift, samples),
                Op::Norm(n) => n.update(lr_shift, samples),
                _ => {}
            }
        }
    }
    pub fn nonfinite_parameters(&self) -> usize {
        self.ops
            .iter()
            .map(|op| match op {
                Op::Conv(c) => c.params.nonfinite(),
                Op::Projection(p) => p.nonfinite_parameters(),
                Op::Linear(c) => c.params.nonfinite(),
                Op::Norm(n) => n
                    .channels
                    .iter()
                    .flat_map(|c| [c.mean, c.var, c.gamma, c.beta])
                    .filter(|v| !v.is_finite())
                    .count(),
                _ => 0,
            })
            .sum()
    }
}

fn save_parameters(params: &Parameters, writer: &mut integers::checkpoint::Writer) {
    for values in [
        &params.weights,
        &params.bias,
        &params.velocity_weights,
        &params.velocity_bias,
    ] {
        writer.f32s(values);
    }
}

fn load_parameters(
    params: &mut Parameters,
    reader: &mut integers::checkpoint::Reader<'_>,
) -> Result<(), String> {
    for values in [
        &mut params.weights,
        &mut params.bias,
        &mut params.velocity_weights,
        &mut params.velocity_bias,
    ] {
        reader.f32s(values)?;
    }
    Ok(())
}

/// The *only* shared numerical data are decoded initial parameters. Each model
/// has independent forward/backward/update implementations thereafter.
pub fn build_models(seed: u64) -> (Sequential, CnnFp32) {
    seed_rng(seed);
    let mut integer = Sequential::new();
    let mut ops = Vec::new();

    let a = Conv2D::new(1, 4, 3, 3, 28, 28, SHIFT, SHIFT, BITS)
        .with_grad_clip(GRAD_CLIP)
        .with_momentum(MOM_SHIFT);
    ops.push(Op::Conv(Convolution::from_integer(&a)));
    integer.add(a);
    integer.add(ReLU::new());
    ops.push(Op::Relu);
    integer.add(MaxPool2D::new(4, 26, 26, 2, 2));
    ops.push(Op::Pool(Pool::new(4, 26, 26, 2, 2)));

    let b = Conv2D::new(4, 8, 3, 3, 13, 13, SHIFT, SHIFT, BITS)
        .with_grad_clip(GRAD_CLIP)
        .with_momentum(MOM_SHIFT);
    ops.push(Op::Conv(Convolution::from_integer(&b)));
    integer.add(b);
    integer.add(ReLU::new());
    ops.push(Op::Relu);
    integer.add(MaxPool2D::new(8, 11, 11, 2, 2));
    ops.push(Op::Pool(Pool::new(8, 11, 11, 2, 2)));

    integer.add(Flatten);
    ops.push(Op::Flatten);
    let c = Linear::new(200, 64, SHIFT, SHIFT, BITS)
        .with_grad_clip(GRAD_CLIP)
        .with_momentum(MOM_SHIFT);
    ops.push(Op::Linear(Dense::from_integer(&c)));
    integer.add(c);
    integer.add(ReLU::new());
    ops.push(Op::Relu);
    let d = Linear::new(64, 10, SHIFT, SHIFT, BITS)
        .with_grad_clip(GRAD_CLIP)
        .with_momentum(MOM_SHIFT);
    ops.push(Op::Linear(Dense::from_integer(&d)));
    integer.add(d);
    (
        integer,
        CnnFp32 {
            ops,
            inputs: Vec::new(),
            input_features: 784,
            classes: 10,
        },
    )
}

/**
 * Paired depth stress models for #38.
 *
 * A fixed pair of convolutional stages uses 3x3 spatial convolution followed
 * by optional 1x1 convolutions, ReLU after each convolution and a 2x2 pool
 * after each stage. 4, 8, 12, 16, and 20 convolutional layers thus keep the
 * same spatial geometry (28 -> 13 -> 5), dense head and channel widths.
 * More layers test gradient and precision propagation at unchanged feature
 * map geometry; 1x1 convolutions do not expand the spatial receptive field.
 * The extra 1x1 layers isolate gradient propagation without adding a
 * padding implementation or silently changing the classifier dimensions.
 *
 * The earlier v1 narrow/deep control plateaued near 10% for BOTH backends.
 * v2 uses an approximate He-uniform fan-in scaling (×5/2 vs original
 * ×sqrt(6)) ONLY at initialization for layers feeding ReLU. Multiplication
 * is deterministic integer preparation, and FP32 receives precisely the
 * same already-initialized dyadic weights via its independent decoder.
 * This does not change Conv2D::new or production weight initialization.
 */
fn scale_relu_initial_weights(weights: &mut [Dyadic]) {
    for value in weights {
        value.v = i32::try_from((value.v as i64 * 5) / 2)
            .expect("depth experiment: He-scaled initial weight overflow");
    }
}

// The reference pipeline flattens every sample, including pool outputs.
struct Adaptive {
    layer: Affine,
    norm: Option<Norm>,
    input: Vec<usize>,
    output: Vec<usize>,
}
impl Module for Adaptive {
    fn training_arithmetic(&self) -> TrainingArithmetic {
        TrainingArithmetic::IntegerOnly
    }
    fn name(&self) -> &'static str {
        "DepthAdaptive"
    }
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        let mut writer = integers::checkpoint::Writer::default();
        writer.u64(self.input.len() as u64);
        for &dimension in &self.input {
            writer.u64(dimension as u64);
        }
        writer.u64(self.output.len() as u64);
        for &dimension in &self.output {
            writer.u64(dimension as u64);
        }
        writer.bytes(&self.layer.save_training_state()?);
        match &self.norm {
            Some(norm) => {
                writer.u32(1);
                writer.bytes(&norm.save_training_state()?);
            }
            None => writer.u32(0),
        }
        Ok(writer.0)
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = integers::checkpoint::Reader::new(state);
        let input_len = usize::try_from(reader.u64()?).map_err(|error| error.to_string())?;
        if input_len != self.input.len() {
            return Err("adaptive checkpoint input rank mismatch".into());
        }
        for &dimension in &self.input {
            if usize::try_from(reader.u64()?).map_err(|error| error.to_string())? != dimension {
                return Err("adaptive checkpoint input shape mismatch".into());
            }
        }
        let output_len = usize::try_from(reader.u64()?).map_err(|error| error.to_string())?;
        if output_len != self.output.len() {
            return Err("adaptive checkpoint output rank mismatch".into());
        }
        for &dimension in &self.output {
            if usize::try_from(reader.u64()?).map_err(|error| error.to_string())? != dimension {
                return Err("adaptive checkpoint output shape mismatch".into());
            }
        }
        self.layer
            .load_training_state(reader.blob().map_err(|error| error.to_string())?)?;
        match (self.norm.as_mut(), reader.u32()?) {
            (Some(norm), 1) => {
                norm.load_training_state(reader.blob().map_err(|error| error.to_string())?)?;
            }
            (None, 0) => {}
            _ => return Err("adaptive checkpoint normalization mismatch".into()),
        }
        reader.finish().map_err(|error| error.to_string())
    }
    fn forward(&mut self, x: &TensorView) -> Tensor {
        let mut t = x.to_tensor();
        t.shape = self.input.clone();
        let mut y = self.layer.forward(&t.view());
        if let Some(n) = &mut self.norm {
            y = n.forward(&y.view())
        }
        y.shape = vec![y.data.len()];
        y
    }
    fn backward(&mut self, g: &TensorView) -> Tensor {
        let mut t = g.to_tensor();
        t.shape = vec![1, g.data.len()];
        let mut dx = self.backward_batch(&t);
        dx.shape.remove(0);
        dx
    }
    fn forward_batch(&mut self, x: &Tensor) -> Tensor {
        let mut t = x.clone();
        t.shape.truncate(1);
        t.shape.extend(&self.input);
        let mut y = self.layer.forward_batch(&t);
        if let Some(n) = &mut self.norm {
            y = n.forward_batch(&y)
        }
        y.shape = vec![x.shape[0], y.data.len() / x.shape[0]];
        y
    }
    fn backward_batch(&mut self, g: &Tensor) -> Tensor {
        let mut t = g.clone();
        t.shape.truncate(1);
        t.shape.extend(&self.output);
        if let Some(n) = &mut self.norm {
            t = n.backward_batch(&t)
        }
        for d in &mut t.data {
            let bound = (i64::from(GRAD_CLIP) << d.s) >> SHIFT;
            d.v = i64::from(d.v).clamp(-bound, bound) as i32;
        }
        let mut dx = self.layer.backward_batch(&t);
        dx.shape = vec![g.shape[0], dx.data.len() / g.shape[0]];
        dx
    }
    fn update(&mut self, lr: u32) {
        if let Some(n) = &mut self.norm {
            n.update(lr)
        }
        self.layer.update(lr)
    }
    fn zero_grad(&mut self) {
        if let Some(n) = &mut self.norm {
            n.zero_grad()
        }
        self.layer.zero_grad()
    }
    fn set_training(&mut self, training: bool) {
        if let Some(n) = &mut self.norm {
            n.set_training(training)
        }
    }
}
fn add_dense(net: &mut Sequential, l: Linear, adaptive: bool) {
    if adaptive {
        net.add(Adaptive {
            norm: None,
            input: vec![l.weights.shape[1]],
            output: vec![l.weights.shape[0]],
            layer: Affine::linear(l.weights, l.biases, Precision::Adaptive(ADAPTIVE_BITS))
                .with_momentum(1, MOM_SHIFT),
        });
    } else {
        net.add(l)
    }
}
#[derive(Clone, Copy)]
struct DepthOptions {
    adaptive: bool,
    treatment: Treatment,
}
fn add_depth_conv(
    integer: &mut Sequential,
    ops: &mut Vec<Op>,
    cin: usize,
    cout: usize,
    spatial: usize,
    kernel: usize,
    options: DepthOptions,
) -> usize {
    let mut conv = Conv2D::new(
        cin, cout, kernel, kernel, spatial, spatial, SHIFT, SHIFT, BITS,
    )
    .with_grad_clip(GRAD_CLIP)
    .with_momentum(MOM_SHIFT);
    scale_relu_initial_weights(&mut conv.kernels.data);
    ops.push(Op::Conv(Convolution::from_integer(&conv)));
    if options.treatment.bn() {
        ops.push(Op::Norm(BatchNorm::new(cout)))
    }
    if options.adaptive {
        conv.kernels.shape = vec![cout, cin, kernel, kernel];
        let side = spatial - kernel + 1;
        integer.add(Adaptive {
            norm: options.treatment.bn().then(|| Norm::batch(cout)),
            input: vec![cin, spatial, spatial],
            output: vec![cout, side, side],
            layer: Affine::conv2d(
                conv.kernels,
                conv.biases,
                Precision::Adaptive(ADAPTIVE_BITS),
            )
            .with_momentum(1, MOM_SHIFT),
        });
    } else {
        integer.add(conv);
    }
    spatial - kernel + 1
}

fn stage(
    integer: &mut Sequential,
    ops: &mut Vec<Op>,
    cin: usize,
    cout: usize,
    spatial: usize,
    depth: usize,
    options: DepthOptions,
) -> usize {
    let side = add_depth_conv(integer, ops, cin, cout, spatial, 3, options);
    integer.add(ReLU::new());
    ops.push(Op::Relu);
    // Keep stage transitions outside shortcuts. Pair the shape-preserving
    // 1x1 convolutions; the odd final convolution gets a one-layer shortcut.
    let mut remaining = depth - 1;
    while remaining > 0 {
        if options.treatment.residual() {
            let mut branch = Sequential::new();
            ops.push(Op::BeginSkip);
            let count = remaining.min(2);
            for i in 0..count {
                if i > 0 {
                    branch.add(ReLU::new());
                    ops.push(Op::Relu);
                }
                add_depth_conv(&mut branch, ops, cout, cout, side, 1, options);
            }
            integer.add(Residual::new(branch));
            ops.push(Op::EndSkip);
            remaining -= count;
        } else {
            add_depth_conv(integer, ops, cout, cout, side, 1, options);
            remaining -= 1;
        }
        integer.add(ReLU::new());
        ops.push(Op::Relu);
    }
    integer.add(MaxPool2D::new(cout, side, side, 2, 2));
    ops.push(Op::Pool(Pool::new(cout, side, side, 2, 2)));
    side / 2
}

pub fn build_depth_models(seed: u64, conv_layers: usize, adaptive: bool) -> (Sequential, CnnFp32) {
    build_depth_variant(seed, conv_layers, adaptive, Treatment::Plain)
}
pub fn build_depth_variant(
    seed: u64,
    conv_layers: usize,
    adaptive: bool,
    treatment: Treatment,
) -> (Sequential, CnnFp32) {
    assert!(
        adaptive || treatment == Treatment::Plain,
        "interventions require adaptive layers"
    );
    assert!(
        matches!(conv_layers, 4 | 8 | 12 | 16 | 20),
        "only the predeclared 4/8/12/16/20-layer depth study is supported"
    );
    seed_rng(seed);
    let mut integer = Sequential::new();
    let mut ops = Vec::new();
    let per_stage = conv_layers / 2;

    let options = DepthOptions {
        adaptive,
        treatment,
    };
    let spatial = stage(&mut integer, &mut ops, 1, 4, 28, per_stage, options);
    let spatial = stage(&mut integer, &mut ops, 4, 8, spatial, per_stage, options);
    assert_eq!(spatial, 5, "frozen spatial contract");

    integer.add(Flatten);
    ops.push(Op::Flatten);
    let mut dense = Linear::new(8 * spatial * spatial, 64, SHIFT, SHIFT, BITS)
        .with_grad_clip(GRAD_CLIP)
        .with_momentum(MOM_SHIFT);
    scale_relu_initial_weights(&mut dense.weights.data);
    ops.push(Op::Linear(Dense::from_integer(&dense)));
    add_dense(&mut integer, dense, adaptive);
    integer.add(ReLU::new());
    ops.push(Op::Relu);
    let head = Linear::new(64, 10, SHIFT, SHIFT, BITS)
        .with_grad_clip(GRAD_CLIP)
        .with_momentum(MOM_SHIFT);
    ops.push(Op::Linear(Dense::from_integer(&head)));
    add_dense(&mut integer, head, adaptive);

    (
        integer,
        CnnFp32 {
            ops,
            inputs: Vec::new(),
            input_features: 784,
            classes: 10,
        },
    )
}

// The original MaxPool2D API returns flattened rows. Restore the known
// spatial layout on both paths without changing its public shape contract.
struct SpatialPool(MaxPool2D);

impl SpatialPool {
    fn restore(&self, mut output: Tensor, batch: Option<usize>, side: usize) -> Tensor {
        output.shape.clear();
        output.shape.extend(batch);
        output.shape.extend([self.0.channels, side, side]);
        output
    }
}

impl Module for SpatialPool {
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        if state.is_empty() {
            Ok(())
        } else {
            Err("spatial-pool checkpoint must be empty".into())
        }
    }
    fn training_arithmetic(&self) -> TrainingArithmetic {
        TrainingArithmetic::IntegerOnly
    }

    fn name(&self) -> &'static str {
        "SpatialMaxPool2D"
    }

    fn forward(&mut self, input: &TensorView) -> Tensor {
        let result = self.0.forward(input);
        self.restore(result, None, self.0.in_h / 2)
    }

    fn forward_batch(&mut self, input: &Tensor) -> Tensor {
        let result = self.0.forward_batch(input);
        self.restore(result, Some(input.shape[0]), self.0.in_h / 2)
    }

    fn backward(&mut self, grad: &TensorView) -> Tensor {
        let result = self.0.backward(grad);
        self.restore(result, None, self.0.in_h)
    }

    fn backward_batch(&mut self, grad: &Tensor) -> Tensor {
        let result = self.0.backward_batch(grad);
        self.restore(result, Some(grad.shape[0]), self.0.in_h)
    }

    fn update(&mut self, _: u32) {}
    fn zero_grad(&mut self) {}
}

fn cifar_conv(
    net: &mut Sequential,
    ops: &mut Vec<Op>,
    cin: usize,
    cout: usize,
    side: usize,
    kernel: usize,
    padded: bool,
) -> usize {
    let output = spatial_affine(net, ops, cin, cout, side, kernel, padded);
    add_batch_norm(net, ops, cout);
    output
}

fn add_batch_norm(net: &mut Sequential, ops: &mut Vec<Op>, cout: usize) {
    ops.push(Op::Norm(BatchNorm::new(cout)));
    net.add(Norm::batch(cout));
}

fn spatial_affine(
    net: &mut Sequential,
    ops: &mut Vec<Op>,
    cin: usize,
    cout: usize,
    side: usize,
    kernel: usize,
    padded: bool,
) -> usize {
    if padded {
        let pad = Pad2D {
            channels: cin,
            side,
        };
        net.add(pad);
        ops.push(Op::Pad(pad));
    }
    let input_side = side + if padded { 2 } else { 0 };
    let mut conv = Conv2D::new(
        cin, cout, kernel, kernel, input_side, input_side, 12, 12, 32,
    );
    scale_relu_initial_weights(&mut conv.kernels.data);
    let mut reference = Convolution::from_integer(&conv);
    reference.params.max_grad = f32::INFINITY;
    ops.push(Op::Conv(reference));
    conv.kernels.shape = vec![cout, cin, kernel, kernel];
    net.add(Affine::conv2d(conv.kernels, conv.biases, Precision::Adaptive(32)).with_momentum(1, 1));
    input_side - kernel + 1
}

fn add_relu(net: &mut Sequential, ops: &mut Vec<Op>) {
    net.add(ReLU::new());
    ops.push(Op::Relu);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CifarArchitecture {
    ResNet20,
    Residual,
    DeepResidual,
    Bottleneck,
    Plain,
}

fn resnet20(width: usize) -> (Sequential, CnnFp32) {
    let mut net = Sequential::new();
    let mut ops = Vec::new();
    cifar_conv(&mut net, &mut ops, 3, width, 32, 3, true);
    add_relu(&mut net, &mut ops);
    let mut cin = width;
    let mut side = 32;
    for stage in 0..3 {
        let cout = width << stage;
        for _ in 0..3 {
            let mut body = Sequential::new();
            let projection = if cin != cout {
                let mut shortcut = Sequential::new();
                // Sampling commutes with the shortcut's pointwise convolution.
                shortcut.add(Stride2(side));
                let mut shortcut_ops = vec![Op::Stride2(side)];
                cifar_conv(
                    &mut shortcut,
                    &mut shortcut_ops,
                    cin,
                    cout,
                    side / 2,
                    1,
                    false,
                );
                ops.push(Op::Projection(Box::new(CnnFp32 {
                    ops: shortcut_ops,
                    inputs: vec![],
                    input_features: cin * side * side,
                    classes: cout * (side / 2) * (side / 2),
                })));
                spatial_affine(&mut body, &mut ops, cin, cout, side, 3, true);
                body.add(Stride2(side));
                ops.push(Op::Stride2(side));
                side /= 2;
                add_batch_norm(&mut body, &mut ops, cout);
                Some(shortcut)
            } else {
                ops.push(Op::BeginSkip);
                cifar_conv(&mut body, &mut ops, cin, cout, side, 3, true);
                None
            };
            add_relu(&mut body, &mut ops);
            cifar_conv(&mut body, &mut ops, cout, cout, side, 3, true);
            net.add(match projection {
                Some(p) => Residual::with_projection(body, p),
                None => Residual::new(body),
            });
            ops.push(Op::EndSkip);
            add_relu(&mut net, &mut ops);
            cin = cout;
        }
    }
    net.add(GlobalMean8);
    ops.push(Op::GlobalMean8);
    cifar_head(net, ops, cin)
}

/// CIFAR models with independently implemented FP32 and adaptive integer math.
/// The plain control has the same layers and parameters but no shortcut sums.
pub fn build_cifar_spatial(width: usize, architecture: CifarArchitecture) -> (Sequential, CnnFp32) {
    if architecture == CifarArchitecture::ResNet20 {
        return resnet20(width);
    }
    let mut net = Sequential::new();
    let mut ops = Vec::new();
    let mut side = 32;
    let mut cin = 3;
    let blocks = if architecture == CifarArchitecture::DeepResidual {
        2
    } else {
        1
    };
    let residual = architecture != CifarArchitecture::Plain;
    for stage in 0..3 {
        let cout = width << stage;
        let kernel = if stage == 0 { 3 } else { 1 };
        side = cifar_conv(&mut net, &mut ops, cin, cout, side, kernel, false);
        add_relu(&mut net, &mut ops);
        net.add(SpatialPool(MaxPool2D::new(cout, side, side, 2, 2)));
        ops.push(Op::Pool(Pool::new(cout, side, side, 2, 2)));
        side /= 2;
        for _ in 0..blocks {
            let mut branch = Sequential::new();
            let body = if residual {
                ops.push(Op::BeginSkip);
                &mut branch
            } else {
                &mut net
            };
            if architecture == CifarArchitecture::Bottleneck {
                let inner = (cout / 2).max(1);
                cifar_conv(body, &mut ops, cout, inner, side, 1, false);
                add_relu(body, &mut ops);
                cifar_conv(body, &mut ops, inner, inner, side, 3, true);
                add_relu(body, &mut ops);
                cifar_conv(body, &mut ops, inner, cout, side, 1, false);
            } else {
                cifar_conv(body, &mut ops, cout, cout, side, 3, true);
                add_relu(body, &mut ops);
                cifar_conv(body, &mut ops, cout, cout, side, 3, true);
            }
            if residual {
                net.add(Residual::new(branch));
                ops.push(Op::EndSkip);
            }
            add_relu(&mut net, &mut ops);
        }
        cin = cout;
    }
    cifar_head(net, ops, cin * side * side)
}

fn cifar_head(mut net: Sequential, mut ops: Vec<Op>, features: usize) -> (Sequential, CnnFp32) {
    let head = Linear::new(features, 100, 12, 12, 32);
    let mut reference = Dense::from_integer(&head);
    reference.params.max_grad = f32::INFINITY;
    ops.push(Op::Linear(reference));
    net.add(Affine::linear(head.weights, head.biases, Precision::Adaptive(32)).with_momentum(1, 1));
    (
        net,
        CnnFp32 {
            ops,
            inputs: Vec::new(),
            input_features: 3 * 32 * 32,
            classes: 100,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resnet_sampling_transpose_and_channel_means() {
        let x = Tensor::from_vec(
            (0..16).map(|v| Dyadic::new(v - 8, 0)).collect(),
            vec![1, 4, 4],
        );
        let mut stride = Stride2(4);
        let y = stride.forward(&x.view());
        assert_eq!(y.data, [-8, -6, 0, 2].map(|v| Dyadic::new(v, 0)));
        let dx = stride.backward(&y.view());
        assert_eq!(
            dx.data.iter().map(|d| d.v).collect::<Vec<_>>(),
            [-8, 0, -6, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0]
        );
        let mut avg = GlobalMean8;
        let mut data = vec![Dyadic::new(0, 0); 128];
        data[0] = Dyadic::new(-3, 1);
        data[1] = Dyadic::new(1, 2);
        data[64] = Dyadic::new(i32::MAX, 0);
        let y = avg.forward(&Tensor::from_vec(data, vec![2, 8, 8]).view());
        assert_eq!(y.data[0].to_f64(), -1.25 / 64.);
        assert_eq!(y.data[1].to_f64(), i32::MAX as f64 / 64.);
        let dx = avg.backward(&Tensor::from_vec(vec![Dyadic::new(-1, 1)], vec![1]).view());
        assert_eq!(dx.shape, [1, 8, 8]);
        assert!(dx.data.iter().all(|d| d.to_f64() == -1. / 128.));
    }

    #[test]
    fn padding_has_zero_border_and_crops_its_backward_gradient() {
        let mut pad = Pad2D {
            channels: 1,
            side: 2,
        };
        let input = [
            Dyadic::new(7, 3),
            Dyadic::new(-8, 1),
            Dyadic::new(3, 5),
            Dyadic::new(-1, 0),
        ];
        let tensor = Tensor::from_vec(input.to_vec(), vec![1, 2, 2]);
        let padded = pad.forward(&tensor.view());
        let mut expected = [Dyadic::new(0, 0); 16];
        for (index, value) in [5, 6, 9, 10].into_iter().zip(input) {
            expected[index] = value;
        }
        assert_eq!(padded.shape, [1, 4, 4]);
        assert_eq!(padded.data, expected);

        let gradient = Tensor::from_vec(
            (0..16).map(|i| Dyadic::new(i - 8, i as u32)).collect(),
            vec![1, 4, 4],
        );
        let observed = pad.backward(&gradient.view());
        assert_eq!(observed.shape, tensor.shape);
        assert_eq!(observed.data, [5, 6, 9, 10].map(|i| gradient.data[i]));
    }

    #[test]
    fn cifar_spatial_pair_passes_logits_and_training_with_partial_batch() {
        for architecture in [
            CifarArchitecture::Residual,
            CifarArchitecture::Plain,
            CifarArchitecture::DeepResidual,
            CifarArchitecture::Bottleneck,
            CifarArchitecture::ResNet20,
        ] {
            seed_rng(7477);
            let (mut integer, mut fp32) = build_cifar_spatial(2, architecture);
            let mut pixels = integers::rng::XorShift64::new(0x9977_3355);
            let input = Tensor::from_vec(
                (0..2 * 3 * 32 * 32)
                    .map(|_| Dyadic::new(pixels.gen_range(256) as i32 - 128, 7))
                    .collect(),
                vec![2, 3, 32, 32],
            );
            integer.set_training(false);
            let logits = integer.forward_batch(&input);
            let reference = fp32.forward_rows(decode_batch(&input), false);
            assert_eq!(logits.shape, [2, 100]);
            for (row, expected) in logits.iter().zip(reference) {
                for (value, wanted) in row.data.iter().zip(expected) {
                    assert!((decode(*value) - wanted).abs() < 0.002);
                }
            }

            integer.set_training(true);
            integer.zero_grad();
            let scores = integer.forward_batch(&input);
            let (loss, gradient) = integers::nn::research::cross_entropy(&scores, &[37, 94]);
            integer.backward_batch(&gradient);
            integer.update(4);
            let (_, reference_loss) = fp32.train_cifar_batch(&input, &[37, 94], 4);
            let integer_loss = loss.data.iter().map(|d| d.to_f64()).sum::<f64>();
            assert!((integer_loss - reference_loss).abs() < 0.002);
            assert_eq!(fp32.nonfinite_parameters(), 0);

            integer.set_training(false);
            let after = integer.forward_batch(&input);
            assert_ne!(after.data, logits.data);
            let reference = fp32.forward_rows(decode_batch(&input), false);
            let max_error = after
                .data
                .iter()
                .copied()
                .map(decode)
                .zip(reference.into_iter().flatten())
                .map(|(value, wanted)| (value - wanted).abs())
                .fold(0.0, f32::max);
            // Fixture tolerance after stochastic Q12 updates and normalization;
            // the unchanged-parameter forward check above is tighter.
            assert!(max_error < 0.04, "{architecture:?}: {max_error}");

            let integer_state = integer.save_training_state().unwrap();
            let fp32_state = fp32.save_training_state().unwrap();
            seed_rng(7477);
            let (mut restored_integer, mut restored_fp32) = build_cifar_spatial(2, architecture);
            restored_integer
                .load_training_state(&integer_state)
                .unwrap();
            restored_fp32.load_training_state(&fp32_state).unwrap();
            restored_integer.set_training(false);
            integer.set_training(false);
            seed_rng(991);
            let restored_logits = restored_integer.forward_batch(&input);
            seed_rng(991);
            let original_logits = integer.forward_batch(&input);
            assert_eq!(
                restored_logits.data, original_logits.data,
                "{architecture:?}"
            );
            let restored_reference = restored_fp32.forward_rows(decode_batch(&input), false);
            let expected = fp32.forward_rows(decode_batch(&input), false);
            assert_eq!(restored_reference, expected, "{architecture:?}");
        }
    }
    #[test]
    fn fp32_and_integer_predictions_agree_on_ties() {
        for (scores, expected) in [([0, 0, 0, 0], 3), ([2, 1, 2, 0], 2)] {
            let integer = scores.map(|v| Dyadic::new(v, 7));
            let fp32 = integer.map(decode);
            assert_eq!(integers::argmax(&integer), expected);
            assert_eq!(predict_class(&fp32), expected);
        }
    }
    #[test]
    fn fp32_channel_statistics_and_frozen_eval() {
        let mut bn = BatchNorm::new(2);
        let mut x = vec![vec![1., 1., 5., 5.], vec![3., 3., 5., 5.]];
        bn.forward(&mut x, true);
        assert!((x[0][0] + 1.).abs() < 1e-5 && x[1][2] == 0.);
        let mut dy = vec![vec![1.; 4], vec![1.; 4]];
        bn.backward(&mut dy);
        assert!(dy.iter().flatten().all(|v| v.abs() < 1e-6));
        bn.update(2, 2);
        let mut eval = vec![vec![1., 3., 5., 5.]];
        bn.forward(&mut eval, false);
        assert!((eval[0][0] - 0.25).abs() < 1e-5);
        assert!((eval[0][2] - (4.375 / 0.87501_f32.sqrt() - 0.5)).abs() < 1e-5);
    }

    #[test]
    fn combined_depth_preserves_stages_and_uses_eight_shortcuts() {
        let (mut integer, reference) = build_depth_variant(4242, 16, true, Treatment::Combined);
        assert_eq!(
            reference
                .ops
                .iter()
                .filter(|op| matches!(op, Op::Norm(_)))
                .count(),
            16
        );
        assert_eq!(
            reference
                .ops
                .iter()
                .filter(|op| matches!(op, Op::BeginSkip))
                .count(),
            8
        );
        let input = Tensor::from_vec(
            (0..784).map(|i| Dyadic::new(i % 127 - 63, 7)).collect(),
            vec![1, 784],
        );
        let scores = integer.forward_batch(&input);
        let (_, g) = integers::nn::research::cross_entropy(&scores, &[3]);
        integer.backward_batch(&g);
        integer.update(7);
        integer.set_training(false);
        let eval = integer.forward_batch(&input);
        let single = integer.forward(&input.iter().next().unwrap());
        for (&a, &b) in eval.data.iter().zip(&single.data) {
            assert!((decode(a) - decode(b)).abs() < 1e-4);
        }
    }

    #[test]
    fn matched_interventions_train_and_evaluate() {
        let input: Vec<_> = (0..1568).map(|i| Dyadic::new(i % 127 - 63, 7)).collect();
        let rows: Vec<Vec<_>> = input
            .chunks(784)
            .map(|r| r.iter().copied().map(decode).collect())
            .collect();
        let batch = Tensor::from_vec(input, vec![2, 784]);
        let mut targets = vec![vec![0.; 10]; 2];
        targets[0][1] = 1.;
        targets[1][2] = 1.;
        for treatment in [
            Treatment::BatchNorm,
            Treatment::Residual,
            Treatment::CrossEntropy,
            Treatment::Combined,
        ] {
            let (mut integer, mut reference) = build_depth_variant(1337, 4, true, treatment);
            integer.set_training(true);
            let y = integer.forward_batch(&batch);
            let scores = reference.forward_rows(rows.clone(), true);
            for (v, w) in y.data.iter().zip(scores.iter().flatten()) {
                assert!(
                    (decode(*v) - w).abs() < 0.002,
                    "{treatment:?}: {} vs {w}",
                    decode(*v)
                );
            }
            let grad = if treatment.ce() {
                integers::nn::research::cross_entropy(&y, &[1, 2]).1
            } else {
                let t = Tensor::from_vec(
                    targets
                        .iter()
                        .flatten()
                        .map(|&v| Dyadic::new(v as i32, 0))
                        .collect(),
                    vec![2, 10],
                );
                integers::nn::research::mse_gradient(&y, &t)
            };
            let dx = integer.backward_batch_with_input_grad(&grad);
            let (_, dx_ref) = reference.backward_rows(&scores, &targets, treatment.ce());
            if !treatment.ce() {
                for ((g, y), t) in grad
                    .data
                    .iter()
                    .zip(scores.iter().flatten())
                    .zip(targets.iter().flatten())
                {
                    assert!(
                        (decode(*g) - (y - t)).abs() < 0.002,
                        "{treatment:?} loss {} vs {}",
                        decode(*g),
                        y - t
                    );
                }
            }
            for (v, w) in dx.data.iter().zip(dx_ref.iter().flatten()) {
                assert!(
                    (decode(*v) - w).abs() < 0.003,
                    "{treatment:?} dx: {} vs {w}",
                    decode(*v)
                );
            }
            integer.update(7);
            reference.update(7, 2);
            integer.set_training(false);
            let eval = integer.forward_batch(&batch);
            assert_eq!(eval.shape, [2, 10]);
            assert!(reference.forward(&rows[0]).iter().all(|v| v.is_finite()));
        }
    }
    #[test]
    fn depth_init_scaling_is_deterministic_and_integer_only() {
        let mut weights = [
            Dyadic::new(64, SHIFT),
            Dyadic::new(-7, SHIFT),
            Dyadic::new(0, SHIFT),
        ];
        scale_relu_initial_weights(&mut weights);
        assert_eq!(
            weights,
            [
                Dyadic::new(160, SHIFT),
                Dyadic::new(-17, SHIFT),
                Dyadic::new(0, SHIFT),
            ]
        );
    }

    #[test]
    fn adaptive_depth_uses_the_same_initialization_and_restores_batch_shapes() {
        let (_, mut control) = build_depth_models(4242, 16, false);
        let (mut adaptive, mut reference) = build_depth_models(4242, 16, true);
        let input: Vec<_> = (0..784).map(|i| Dyadic::new(i % 127 - 63, 7)).collect();
        let decoded: Vec<_> = input.iter().copied().map(decode).collect();
        let expected = control.forward(&decoded);
        assert_eq!(expected, reference.forward(&decoded));
        let batch = Tensor::from_vec(input.repeat(2), vec![2, 784]);
        let y = adaptive.forward_batch(&batch);
        assert_eq!(y.shape, [2, 10]);
        for (v, w) in y.data.iter().zip(expected.iter().cycle()) {
            assert!((decode(*v) - w).abs() < 0.0001);
        }
        // A unit gradient produces a full bias LSB at lr=2^-7. A sub-LSB
        // update can legitimately leave every logit unchanged on this seed.
        let dy = Tensor::from_vec(vec![Dyadic::new(1, 0); 20], vec![2, 10]);
        let dx = adaptive.backward_batch_with_input_grad(&dy);
        assert_eq!(dx.shape, batch.shape);
        adaptive.update(7);
        assert_ne!(adaptive.forward_batch(&batch).data, y.data);
    }

    #[test]
    fn depth_models_are_deterministic_and_fp32_backpropagates() {
        for depth in [4, 8, 12, 16, 20] {
            let (mut integer, mut reference) = build_depth_models(1337, depth, false);
            assert_eq!(
                integer
                    .layers
                    .iter()
                    .filter(|layer| layer.name() == "Conv2D")
                    .count(),
                depth
            );
            assert_eq!(
                reference
                    .ops
                    .iter()
                    .filter(|op| matches!(op, Op::Conv(_)))
                    .count(),
                depth
            );
            let input = vec![0.0; 784];
            let target = vec![0.0; 10];
            let output = reference.forward(&input);
            assert_eq!(output.len(), 10);
            assert!(output.iter().all(|x| x.is_finite()));
            reference.zero_grad();
            let prediction = reference.accumulate(&input, &target);
            assert!(prediction < 10);
            reference.update(7, 1);
            assert_eq!(reference.nonfinite_parameters(), 0);
            let zeros = integers::dyadic::Tensor::from_vec(
                vec![Dyadic::new(0, SHIFT); 784],
                vec![1, 28, 28],
            );
            integer.set_training(false);
            let y = integer.forward(&zeros.view());
            assert_eq!(y.data.len(), 10);
        }
    }

    #[test]
    fn pool_ties_overlap_and_gradient_scatter() {
        let mut pool = Pool::new(1, 3, 3, 2, 1);
        let x = [1., 2., 3., 4., 9., 9., 7., 9., 9.];
        assert_eq!(pool.forward(&x), vec![9., 9., 9., 9.]);
        assert_eq!(pool.winners, vec![4, 4, 4, 4]);
        assert_eq!(
            pool.backward(&[1., 2., 3., 4.]),
            vec![0., 0., 0., 0., 10., 0., 0., 0., 0.]
        );
    }
    #[test]
    fn multichannel_conv_accumulates_correct_weight_gradient() {
        let mut c = Conv2D::new(2, 1, 2, 2, 3, 3, 0, 0, 31);
        c.kernels.data.fill(Dyadic::new(1, 0));
        c.biases.data[0] = Dyadic::new(0, 0);
        let mut f = Convolution::from_integer(&c);
        let x: Vec<f32> = (1..=18).map(|n| n as f32).collect();
        assert_eq!(f.forward(&x), vec![60., 68., 84., 92.]);
        let dx = f.backward(&x, &[1., 1., 1., 1.]);
        assert_eq!(dx[4], 4.0); // center of first channel in all 4 windows
        assert_eq!(dx[13], 4.0); // center of second channel
        assert_eq!(f.params.grad_bias, vec![4.]);
        assert_eq!(f.params.grad_weights[0], 1. + 2. + 4. + 5.);
        assert_eq!(f.params.grad_weights[4], 10. + 11. + 13. + 14.);
    }
}
