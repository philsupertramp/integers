use super::*;

// exp(-x) via (1-x/2^24)^(2^24), with Q48 intermediates.
fn exp_neg(x: i128) -> i128 {
    if x >= 32 * Q {
        return 0;
    }
    let mut y = Q * Q - x;
    for _ in 0..24 {
        y = nearest(y * y, Q * Q)
    }
    y
}
fn probabilities(row: &[i128]) -> (Vec<i128>, i128, i128) {
    let max = *row.iter().max().unwrap();
    let mut p: Vec<_> = row.iter().map(|&x| exp_neg(max - x)).collect();
    let z: i128 = p.iter().sum();
    // Round cumulative mass, then difference successive boundaries. Each
    // probability stays within one Q24 unit and the last boundary is exactly Q.
    let (mut mass, mut previous) = (0, 0);
    for v in &mut p {
        mass += *v;
        let boundary = nearest(mass * Q, z);
        *v = boundary - previous;
        previous = boundary;
    }
    (p, max, z)
}
// ln(z) for z >= 1 in Q48. Reduce to [1,2), then use 2 atanh((z-1)/(z+1)).
fn log_sum(mut z: i128) -> i128 {
    let mut result = 0;
    while z >= 2 * Q * Q {
        z >>= 1;
        result += 11629080
    }
    let u = nearest((z - Q * Q) * Q, z + Q * Q);
    let mut power = u;
    for i in (1..=15).step_by(2) {
        result += nearest(2 * power, i);
        power = mul(power, mul(u, u));
    }
    result
}
fn jacobian(p: &[i128], g: &[i128]) -> Vec<i128> {
    let dot = nearest(p.iter().zip(g).map(|(x, y)| x * y).sum(), Q);
    p.iter().zip(g).map(|(&x, &y)| mul(x, y - dot)).collect()
}
/// Returns per-sample losses and unaveraged logits gradients for [N, classes].
/// Trainable modules average at update time.
pub fn cross_entropy(logits: &Tensor, labels: &[usize]) -> (Tensor, Tensor) {
    let x = fixed(logits);
    assert_eq!(logits.shape.len(), 2);
    assert_eq!(labels.len(), logits.shape[0]);
    let mut loss = vec![];
    let mut grad = vec![];
    for (row, &y) in x.chunks_exact(logits.shape[1]).zip(labels) {
        let (mut p, max, z) = probabilities(row);
        loss.push(max - row[y] + log_sum(z));
        p[y] -= Q;
        grad.extend(p);
    }
    (output(&loss, &[labels.len()]), output(&grad, &logits.shape))
}

macro_rules! stateless_params {
    () => {
        common!();
        fn update(&mut self, _: u32) {}
        fn zero_grad(&mut self) {}
    };
}
#[derive(Default)]
pub struct Softmax {
    p: Vec<i128>,
    shape: Vec<usize>,
}
impl Module for Softmax {
    stateless_params!();
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        if state.is_empty() {
            Ok(())
        } else {
            Err("research Softmax checkpoint must be empty".into())
        }
    }
    fn forward_batch(&mut self, x: &Tensor) -> Tensor {
        let v = fixed(x);
        assert!(x.shape.len() >= 2);
        self.shape = x.shape.clone();
        self.p = v
            .chunks_exact(*x.shape.last().unwrap())
            .flat_map(|row| probabilities(row).0)
            .collect();
        output(&self.p, &self.shape)
    }
    fn backward_batch(&mut self, g: &Tensor) -> Tensor {
        assert_eq!(g.shape, self.shape);
        let v = fixed(g);
        let n = *g.shape.last().unwrap();
        let dx: Vec<_> = self
            .p
            .chunks_exact(n)
            .zip(v.chunks_exact(n))
            .flat_map(|(p, y)| jacobian(p, y))
            .collect();
        output(&dx, &self.shape)
    }
}

/// Tanh approximation: GELU(x) = x sigmoid(2 sqrt(2/pi) (x + .044715 x^3)).
#[derive(Default)]
pub struct Gelu {
    derivative: Vec<i128>,
    shape: Vec<usize>,
}
impl Module for Gelu {
    stateless_params!();
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        if state.is_empty() {
            Ok(())
        } else {
            Err("GELU checkpoint must be empty".into())
        }
    }
    fn forward_batch(&mut self, x: &Tensor) -> Tensor {
        let mut v = fixed(x);
        self.shape = x.shape.clone();
        self.derivative.clear();
        for a in &mut v {
            let z = *a;
            if z.abs() >= 8 * Q {
                self.derivative.push(if z > 0 { Q } else { 0 });
                *a = z.max(0);
                continue;
            }
            let c = mul(750193, mul(z, z));
            let h = mul(26772563, mul(z, Q + c));
            let p = probabilities(&[h, 0]).0[0];
            let dh = mul(26772563, Q + 3 * c);
            self.derivative.push(p + mul(z, mul(dh, mul(p, Q - p))));
            *a = mul(z, p);
        }
        output(&v, &self.shape)
    }
    fn backward_batch(&mut self, g: &Tensor) -> Tensor {
        assert_eq!(g.shape, self.shape);
        let dx: Vec<_> = fixed(g)
            .iter()
            .zip(&self.derivative)
            .map(|(&v, &d)| mul(v, d))
            .collect();
        output(&dx, &self.shape)
    }
}

/// Single-head scaled dot-product attention: [N,3,T,D] (Q,K,V) -> [N,T,D].
#[derive(Default)]
pub struct Attention {
    qkv: Vec<i128>,
    p: Vec<i128>,
    shape: Vec<usize>,
    scale: i128,
}
impl Module for Attention {
    stateless_params!();
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        if state.is_empty() {
            Ok(())
        } else {
            Err("attention checkpoint must be empty".into())
        }
    }
    fn forward_batch(&mut self, x: &Tensor) -> Tensor {
        self.qkv = fixed(x);
        let &[n, 3, t, d] = x.shape.as_slice() else {
            panic!("expected [N,3,T,D]")
        };
        assert!(n * t * t <= 1 << 26);
        self.shape = vec![n, t, d];
        self.scale = (d as i128 * Q * Q).isqrt();
        self.p.clear();
        let mut y = vec![];
        for sample in self.qkv.chunks_exact(3 * t * d) {
            let (q, kv) = sample.split_at(t * d);
            let (k, v) = kv.split_at(t * d);
            for query in q.chunks_exact(d) {
                let scores: Vec<_> = k
                    .chunks_exact(d)
                    .map(|key| nearest(query.iter().zip(key).map(|(a, b)| a * b).sum(), self.scale))
                    .collect();
                let p = probabilities(&scores).0;
                for j in 0..d {
                    y.push(nearest((0..t).map(|i| p[i] * v[i * d + j]).sum(), Q));
                }
                self.p.extend(p);
            }
        }
        output(&y, &self.shape)
    }
    fn backward_batch(&mut self, g: &Tensor) -> Tensor {
        assert_eq!(g.shape, self.shape);
        let dy = fixed(g);
        let &[n, t, d] = g.shape.as_slice() else {
            unreachable!()
        };
        let mut dx = vec![0; self.qkv.len()];
        for b in 0..n {
            let base = b * 3 * t * d;
            for i in 0..t {
                let row = b * t + i;
                let p = &self.p[row * t..(row + 1) * t];
                let mut dp = vec![0; t];
                for j in 0..t {
                    for a in 0..d {
                        let vi = base + (2 * t + j) * d + a;
                        let grad = dy[row * d + a];
                        dp[j] += grad * self.qkv[vi];
                        dx[vi] += grad * p[j];
                    }
                    dp[j] = nearest(dp[j], Q);
                }
                for (j, ds) in jacobian(p, &dp).into_iter().enumerate() {
                    for a in 0..d {
                        let qi = base + i * d + a;
                        let ki = base + (t + j) * d + a;
                        dx[qi] += nearest(ds * self.qkv[ki], self.scale);
                        dx[ki] += nearest(ds * self.qkv[qi], self.scale);
                    }
                }
            }
            for v in &mut dx[base + 2 * t * d..base + 3 * t * d] {
                *v = nearest(*v, Q)
            }
        }
        output(&dx, &[n, 3, t, d])
    }
}
