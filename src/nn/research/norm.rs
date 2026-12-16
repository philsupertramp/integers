use super::{affine::Params, *};

/// Batch normalization over N and spatial axes or LayerNorm over the final axis.
pub struct Norm {
    channels: usize,
    batch_mode: bool,
    training: bool,
    running: Vec<(i128, i128)>,
    gamma: Params,
    beta: Params,
    shape: Vec<usize>,
    normalized: Vec<i128>,
    sigma: Vec<i128>,
    frozen: bool,
    samples: usize,
}
impl Norm {
    pub fn batch(channels: usize) -> Self {
        Self::new(channels, true)
    }
    pub fn layer(width: usize) -> Self {
        Self::new(width, false)
    }
    fn new(channels: usize, batch_mode: bool) -> Self {
        let param = |v| {
            Params::new(Tensor::from_vec(
                vec![Dyadic::new(v, 20); channels],
                vec![channels],
            ))
        };
        Self {
            channels,
            batch_mode,
            training: true,
            running: vec![(0, Q * Q); channels],
            gamma: param(1 << 20),
            beta: param(0),
            shape: vec![],
            normalized: vec![],
            sigma: vec![],
            frozen: false,
            samples: 0,
        }
    }
    // (statistics group, affine parameter)
    fn index(&self, i: usize) -> (usize, usize) {
        if self.batch_mode {
            let area = self.normalized.len() / self.shape[0] / self.channels;
            let c = i / area % self.channels;
            (c, c)
        } else {
            (i / self.channels, i % self.channels)
        }
    }
}
impl Module for Norm {
    common!();
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        let mut writer = crate::checkpoint::Writer::default();
        writer.u64(self.channels as u64);
        writer.u64(self.batch_mode as u64);
        for &(mean, variance) in &self.running {
            writer.i128(mean);
            writer.i128(variance);
        }
        Affine::save_params(&self.gamma, &mut writer);
        Affine::save_params(&self.beta, &mut writer);
        Ok(writer.0)
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = crate::checkpoint::Reader::new(state);
        if reader.u64()? != self.channels as u64 || reader.u64()? != self.batch_mode as u64 {
            return Err("normalization checkpoint configuration mismatch".into());
        }
        for (mean, variance) in &mut self.running {
            *mean = reader.i128()?;
            *variance = reader.i128()?;
        }
        Affine::load_params(&mut self.gamma, &mut reader)?;
        Affine::load_params(&mut self.beta, &mut reader)?;
        reader.finish()
    }
    fn set_training(&mut self, training: bool) {
        self.training = training
    }
    fn forward_batch(&mut self, x: &Tensor) -> Tensor {
        let v = fixed(x);
        assert!(x.shape.len() >= 2);
        assert_eq!(
            x.shape[if self.batch_mode {
                1
            } else {
                x.shape.len() - 1
            }],
            self.channels
        );
        self.shape = x.shape.clone();
        self.normalized = vec![0; v.len()];
        self.frozen = self.batch_mode && !self.training;
        let groups = if self.batch_mode {
            self.channels
        } else {
            v.len() / self.channels
        };
        let count = (v.len() / groups) as i128;
        let mut stats = vec![(0, 0); groups];
        if self.frozen {
            stats.clone_from(&self.running);
        } else {
            for (i, &a) in v.iter().enumerate() {
                stats[self.index(i).0].0 += a
            }
            for (m, _) in &mut stats {
                *m = nearest(*m, count)
            }
            for (i, &a) in v.iter().enumerate() {
                let (m, var) = &mut stats[self.index(i).0];
                *var += (a - *m).pow(2);
            }
            for (j, (m, var)) in stats.iter_mut().enumerate() {
                *var = nearest(*var, count);
                if self.batch_mode {
                    let (old_m, old_v) = self.running[j];
                    self.running[j] = (nearest(7 * old_m + *m, 8), nearest(7 * old_v + *var, 8));
                }
            }
        }
        self.sigma = stats
            .iter()
            .map(|(_, var)| (var + Q * Q / 100000).isqrt())
            .collect();
        let mut y = vec![];
        for (i, a) in v.into_iter().enumerate() {
            let (j, c) = self.index(i);
            let z = nearest((a - stats[j].0) * Q, self.sigma[j]);
            self.normalized[i] = z;
            y.push(
                mul(z, self.gamma.value.values[c] as i128 * 16)
                    + self.beta.value.values[c] as i128 * 16,
            );
        }
        output(&y, &self.shape)
    }
    fn backward_batch(&mut self, g: &Tensor) -> Tensor {
        assert_eq!(g.shape, self.shape);
        let mut dx = fixed(g);
        let count = (dx.len() / self.sigma.len()) as i128;
        let mut sums = vec![(0, 0, 0); self.sigma.len()];
        for (i, a) in dx.iter_mut().enumerate() {
            let (j, c) = self.index(i);
            let z = self.normalized[i];
            self.gamma.grad[c] += (*a * z) << 12;
            self.beta.grad[c] += *a << 36;
            *a = mul(*a, self.gamma.value.values[c] as i128 * 16);
            sums[j].0 += *a;
            sums[j].1 += *a * z;
            sums[j].2 += z;
        }
        let projection: Vec<_> = sums
            .into_iter()
            .map(|(sum, dot, sum_z)| {
                let mean = nearest(sum, count);
                // Cached z is rounded and need not sum to zero. Center the
                // upstream gradient before taking its dot product with z.
                let cov = nearest(dot - mean * sum_z, count * Q);
                (mean, cov, nearest(sum_z, count))
            })
            .collect();
        for (i, a) in dx.iter_mut().enumerate() {
            let j = self.index(i).0;
            if !self.frozen {
                let (mean, cov, mean_z) = projection[j];
                *a -= mean + mul(self.normalized[i] - mean_z, cov);
            }
            *a = nearest(*a * Q, self.sigma[j]);
        }
        self.samples += g.shape[0];
        output(&dx, &self.shape)
    }
    fn zero_grad(&mut self) {
        self.samples = 0;
        self.gamma.grad.fill(0);
        self.beta.grad.fill(0)
    }
    fn update(&mut self, lr: u32) {
        self.gamma
            .step(self.samples, lr, None, Precision::Fixed(20));
        self.beta.step(self.samples, lr, None, Precision::Fixed(20));
    }
}
