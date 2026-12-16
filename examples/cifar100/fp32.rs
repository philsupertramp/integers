//! Independent FP32 reference. Only the input features and initial parameters
//! come from the integer implementation.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_entropy_and_gradient_match_analytic_probabilities_at_large_logits() {
        let mut logits = [1000.0, 1000.0, 1000.0];
        let loss = cross_entropy(&mut logits, 1, 1);
        assert!((loss - 3.0_f32.ln()).abs() < 1e-6);
        for (actual, expected) in logits.into_iter().zip([1.0 / 3.0, -2.0 / 3.0, 1.0 / 3.0]) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn update_averages_a_partial_batch_before_momentum() {
        let source = Linear::new(1, 1, 12, 12, 32);
        let mut layer = Dense::from_integer(&source);
        let before = layer.weights[0];
        for _ in 0..3 {
            layer.backward(&[2.0], &[0.5], &mut []);
        }
        layer.update(3, 3);
        assert_eq!(layer.weights[0], before - 0.125);
        layer.zero_grad();
        layer.backward(&[2.0], &[0.5], &mut []);
        layer.update(3, 1);
        assert_eq!(layer.weights[0], before - 0.3125);
    }

    #[test]
    fn layer_norm_gradient_matches_centered_difference() {
        let x = [-3.0, -0.5, 1.0, 3.0];
        let gradient = [2.0, 0.6, -0.5, 1.0];
        let mut norm = LayerNorm::new(x.len());
        norm.gamma.copy_from_slice(&[0.5, 1.3, 0.9, 0.1]);
        let objective = |input: &[f32]| {
            norm.forward(input)
                .0
                .iter()
                .zip(gradient)
                .map(|(&y, g)| y * g)
                .sum::<f32>()
        };
        let expected = std::array::from_fn::<_, 4, _>(|i| {
            let mut plus = x;
            let mut minus = x;
            plus[i] += 0.001;
            minus[i] -= 0.001;
            (objective(&plus) - objective(&minus)) / 0.002
        });
        let (_, cache) = norm.forward(&x);
        let mut actual = gradient;
        norm.backward(cache, &mut actual);
        for (a, e) in actual.into_iter().zip(expected) {
            assert!((a - e).abs() < 0.001);
        }
    }
}
use integers::nn::Linear;

use super::{Tensor, UNIT};

struct Dense {
    weights: Vec<f32>,
    bias: Vec<f32>,
    grad_weights: Vec<f32>,
    grad_bias: Vec<f32>,
    velocity_weights: Vec<f32>,
    velocity_bias: Vec<f32>,
}

impl Dense {
    fn from_integer(layer: &Linear) -> Self {
        let decode = |values: &Tensor| values.data.iter().map(|x| x.to_f64() as f32).collect();
        let nw = layer.weights.data.len();
        let nb = layer.biases.data.len();
        Self {
            weights: decode(&layer.weights),
            bias: decode(&layer.biases),
            grad_weights: vec![0.0; nw],
            grad_bias: vec![0.0; nb],
            velocity_weights: vec![0.0; nw],
            velocity_bias: vec![0.0; nb],
        }
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = self.bias.clone();
        for (y, weights) in y.iter_mut().zip(self.weights.chunks_exact(x.len())) {
            for (&w, &x) in weights.iter().zip(x) {
                *y += w * x;
            }
        }
        y
    }

    fn backward(&mut self, x: &[f32], dy: &[f32], dx: &mut [f32]) {
        for ((dw, db), &gradient) in self
            .grad_weights
            .chunks_exact_mut(x.len())
            .zip(&mut self.grad_bias)
            .zip(dy)
        {
            *db += gradient;
            for (dw, &x) in dw.iter_mut().zip(x) {
                *dw += gradient * x;
            }
        }
        if !dx.is_empty() {
            for (weights, &gradient) in self.weights.chunks_exact(x.len()).zip(dy) {
                for (dx, &w) in dx.iter_mut().zip(weights) {
                    *dx += gradient * w;
                }
            }
        }
    }

    fn zero_grad(&mut self) {
        self.grad_weights.fill(0.0);
        self.grad_bias.fill(0.0);
    }

    fn update(&mut self, lr_shift: u32, samples: usize) {
        let lr = 2.0_f32.powi(-(lr_shift as i32));
        let inv_batch = 1.0 / samples as f32;
        for (params, velocity, gradient) in [
            (
                &mut self.weights,
                &mut self.velocity_weights,
                &self.grad_weights,
            ),
            (&mut self.bias, &mut self.velocity_bias, &self.grad_bias),
        ] {
            for ((p, v), &g) in params.iter_mut().zip(velocity).zip(gradient) {
                *v = 0.5 * *v + g * inv_batch;
                *p -= lr * *v;
            }
        }
    }
}

pub(super) struct Reference {
    hidden: Dense,
    output: Dense,
    norm: Option<LayerNorm>,
}

struct LayerNorm {
    gamma: Vec<f32>,
    beta: Vec<f32>,
    grad_gamma: Vec<f32>,
    grad_beta: Vec<f32>,
}

struct Normalized {
    values: Vec<f32>,
    inv_sigma: f32,
}

impl LayerNorm {
    fn new(width: usize) -> Self {
        Self {
            gamma: vec![1.0; width],
            beta: vec![0.0; width],
            grad_gamma: vec![0.0; width],
            grad_beta: vec![0.0; width],
        }
    }

    fn forward(&self, x: &[f32]) -> (Vec<f32>, Normalized) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let variance = x.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / n;
        let inv_sigma = (variance + 1e-5).sqrt().recip();
        let values: Vec<_> = x.iter().map(|&v| (v - mean) * inv_sigma).collect();
        let y = values
            .iter()
            .zip(&self.gamma)
            .zip(&self.beta)
            .map(|((&z, &gamma), &beta)| z * gamma + beta)
            .collect();
        (y, Normalized { values, inv_sigma })
    }

    fn backward(&mut self, cache: Normalized, dy: &mut [f32]) {
        let n = dy.len() as f32;
        for (i, g) in dy.iter_mut().enumerate() {
            self.grad_gamma[i] += *g * cache.values[i];
            self.grad_beta[i] += *g;
            *g *= self.gamma[i];
        }
        let mean = dy.iter().sum::<f32>() / n;
        let cov = dy
            .iter()
            .zip(&cache.values)
            .map(|(&g, &z)| g * z)
            .sum::<f32>()
            / n;
        for (g, z) in dy.iter_mut().zip(cache.values) {
            *g = (*g - mean - z * cov) * cache.inv_sigma;
        }
    }

    fn zero_grad(&mut self) {
        self.grad_gamma.fill(0.0);
        self.grad_beta.fill(0.0);
    }

    fn update(&mut self, lr_shift: u32, samples: usize) {
        let step = 2.0_f32.powi(-(lr_shift as i32)) / samples as f32;
        for (gamma, dg) in self.gamma.iter_mut().zip(&self.grad_gamma) {
            *gamma -= step * dg;
        }
        for (beta, db) in self.beta.iter_mut().zip(&self.grad_beta) {
            *beta -= step * db;
        }
    }
}

fn predict(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

fn cross_entropy(logits: &mut [f32], label: usize, best: usize) -> f32 {
    let max = logits[best];
    let target_gap = max - logits[label];
    for score in &mut *logits {
        *score = (*score - max).exp();
    }
    let sum: f32 = logits.iter().sum();
    for score in &mut *logits {
        *score /= sum;
    }
    logits[label] -= 1.0;
    target_gap + sum.ln()
}

impl Reference {
    pub(super) fn new(hidden: &Linear, output: &Linear, layer_norm: bool) -> Self {
        Self {
            hidden: Dense::from_integer(hidden),
            output: Dense::from_integer(output),
            norm: layer_norm.then(|| LayerNorm::new(hidden.out_features)),
        }
    }

    pub(super) fn save_training_state(&self) -> Result<Vec<u8>, String> {
        let mut writer = integers::checkpoint::Writer::default();
        for values in [
            &self.hidden.weights,
            &self.hidden.bias,
            &self.hidden.velocity_weights,
            &self.hidden.velocity_bias,
            &self.output.weights,
            &self.output.bias,
            &self.output.velocity_weights,
            &self.output.velocity_bias,
        ] {
            writer.f32s(values);
        }
        writer.u64(self.norm.is_some() as u64);
        if let Some(norm) = &self.norm {
            for values in [&norm.gamma, &norm.beta] {
                writer.f32s(values);
            }
        }
        Ok(writer.0)
    }

    pub(super) fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = integers::checkpoint::Reader::new(state);
        for values in [
            &mut self.hidden.weights,
            &mut self.hidden.bias,
            &mut self.hidden.velocity_weights,
            &mut self.hidden.velocity_bias,
            &mut self.output.weights,
            &mut self.output.bias,
            &mut self.output.velocity_weights,
            &mut self.output.velocity_bias,
        ] {
            reader.f32s(values)?;
        }
        if (reader.u64()? != 0) != self.norm.is_some() {
            return Err("FP32 MLP normalization checkpoint mismatch".into());
        }
        if let Some(norm) = &mut self.norm {
            reader.f32s(&mut norm.gamma)?;
            reader.f32s(&mut norm.beta)?;
        }
        reader.finish()
    }

    fn forward(&self, input: &[f32]) -> (Vec<f32>, Vec<f32>, Option<Normalized>) {
        let hidden = self.hidden.forward(input);
        let (mut hidden, cache) = if let Some(norm) = &self.norm {
            let (y, cache) = norm.forward(&hidden);
            (y, Some(cache))
        } else {
            (hidden, None)
        };
        hidden.iter_mut().for_each(|v| *v = v.max(0.0));
        let output = self.output.forward(&hidden);
        (hidden, output, cache)
    }

    pub(super) fn predict(&self, batch: &Tensor, mirrored: Option<&Tensor>) -> Vec<usize> {
        let logits = |row: &[integers::Dyadic]| {
            let input: Vec<_> = row.iter().map(|x| x.v as f32 / UNIT as f32).collect();
            self.forward(&input).1
        };
        if let Some(mirrored) = mirrored {
            batch
                .iter()
                .zip(mirrored.iter())
                .map(|(row, flip)| {
                    let mut y = logits(row.data);
                    for (score, reflected) in y.iter_mut().zip(logits(flip.data)) {
                        *score += reflected;
                    }
                    predict(&y)
                })
                .collect()
        } else {
            batch.iter().map(|row| predict(&logits(row.data))).collect()
        }
    }

    pub(super) fn train(
        &mut self,
        batch: &Tensor,
        labels: &[usize],
        lr_shift: u32,
    ) -> (usize, f64) {
        self.hidden.zero_grad();
        self.output.zero_grad();
        if let Some(norm) = &mut self.norm {
            norm.zero_grad();
        }
        let mut correct = 0;
        let mut loss = 0.0;
        for (row, &label) in batch.iter().zip(labels) {
            let input: Vec<_> = row.data.iter().map(|x| x.v as f32 / UNIT as f32).collect();
            let (hidden, mut output, cache) = self.forward(&input);
            let prediction = predict(&output);
            correct += usize::from(prediction == label);
            loss += f64::from(cross_entropy(&mut output, label, prediction));
            let mut hidden_gradient = vec![0.0; hidden.len()];
            self.output.backward(&hidden, &output, &mut hidden_gradient);
            for (dy, &y) in hidden_gradient.iter_mut().zip(&hidden) {
                if y <= 0.0 {
                    *dy = 0.0;
                }
            }
            if let Some(norm) = &mut self.norm {
                norm.backward(cache.expect("normalization cache"), &mut hidden_gradient);
            }
            self.hidden.backward(&input, &hidden_gradient, &mut []);
        }
        assert!(loss.is_finite(), "FP32 cross-entropy became nonfinite");
        self.hidden.update(lr_shift, labels.len());
        self.output.update(lr_shift, labels.len());
        if let Some(norm) = &mut self.norm {
            norm.update(lr_shift, labels.len());
        }
        (correct, loss)
    }
}
