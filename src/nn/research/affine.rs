use super::*;
mod conv_kernel;

// Q60 accumulated gradients, one independently scaled velocity block per output.
pub(super) struct Params {
    pub value: Block,
    pub grad: Vec<i128>,
    pub velocity: Vec<Block>,
}
impl Params {
    pub fn new(t: Tensor) -> Self {
        check(&t);
        let value = Block::exact(&t).expect("parameters must share a lossless scale");
        Self {
            value,
            grad: vec![0; t.data.len()],
            velocity: vec![],
        }
    }
    pub fn step(&mut self, n: usize, lr: u32, momentum: Option<(u32, u32)>, precision: Precision) {
        assert!(lr <= 30);
        if n == 0 {
            return;
        }
        let width = self.grad.len() / self.value.shape[0];
        let mut next = Vec::new();
        for (i, g) in self.grad.chunks_exact(width).enumerate() {
            let mut v: Vec<_> = g.iter().map(|&x| nearest(x, n as i128)).collect();
            if let Some((num, s)) = momentum {
                if let Some(old) = self.velocity.get(i) {
                    for (x, &y) in v.iter_mut().zip(&old.values) {
                        *x = x.saturating_add((y as i128 * num as i128) << (60 - old.shift - s));
                    }
                }
                let block = Block::pack(&v, 60, &[width], precision);
                v = block
                    .values
                    .iter()
                    .map(|&x| (x as i128) << (60 - block.shift))
                    .collect();
                next.push(block);
            }
            for (w, x) in self.value.values[i * width..].iter_mut().zip(v) {
                let delta = round(x, 60 + lr - self.value.shift);
                *w = (*w as i128 - delta).clamp(i32::MIN as i128, i32::MAX as i128) as i32;
            }
        }
        self.velocity = next;
    }
}

/// Dense [out,in] or valid stride-one convolution [out,in,kh,kw].
pub struct Affine {
    w: Params,
    b: Params,
    p: Precision,
    momentum: Option<(u32, u32)>,
    early: Option<u32>,
    cache: Option<Cache>,
    samples: usize,
}
// Never quantize an input solely for backward storage. Heterogeneous tensors
// that cannot be packed exactly retain their original per-element scales.
enum Cache {
    Shared(Block),
    Mixed(Tensor),
}
impl Affine {
    pub fn linear(weights: Tensor, bias: Tensor, p: Precision) -> Self {
        assert_eq!(weights.shape.len(), 2);
        Self::new(weights, bias, p)
    }
    pub fn conv2d(weights: Tensor, bias: Tensor, p: Precision) -> Self {
        assert_eq!(weights.shape.len(), 4);
        Self::new(weights, bias, p)
    }
    fn new(w: Tensor, b: Tensor, p: Precision) -> Self {
        assert_eq!(b.shape, [w.shape[0]]);
        Self {
            w: Params::new(w),
            b: Params::new(b),
            p,
            momentum: None,
            early: None,
            cache: None,
            samples: 0,
        }
    }
    /// Control arm: round each product to this scale before addition.
    pub fn round_products(mut self, s: u32) -> Self {
        assert!(s <= 30);
        self.early = Some(s);
        self
    }
    pub fn with_momentum(mut self, num: u32, shift: u32) -> Self {
        assert!(shift <= 30 && num < 1 << shift);
        self.momentum = Some((num, shift));
        self
    }
    pub fn weights(&self) -> Tensor {
        self.w.value.tensor()
    }
    pub fn biases(&self) -> Tensor {
        self.b.value.tensor()
    }
    pub fn velocity(&self) -> &[Block] {
        &self.w.velocity
    }
    pub(super) fn save_params(params: &Params, writer: &mut crate::checkpoint::Writer) {
        writer.u64(params.value.shape.len() as u64);
        for &dim in &params.value.shape {
            writer.u64(dim as u64);
        }
        writer.u32(params.value.shift);
        writer.i32s(&params.value.values);
        writer.u64(params.velocity.len() as u64);
        for block in &params.velocity {
            writer.u32(block.shift);
            writer.i32s(&block.values);
        }
    }
    pub(super) fn load_params(
        params: &mut Params,
        reader: &mut crate::checkpoint::Reader<'_>,
    ) -> Result<(), String> {
        reader.expect_len(params.value.shape.len())?;
        for &dim in &params.value.shape {
            if reader.u64()? != dim as u64 {
                return Err("affine checkpoint shape mismatch".into());
            }
        }
        let shift = reader.u32()?;
        if shift > 30 {
            return Err("affine checkpoint scale out of range".into());
        }
        reader.i32s(&mut params.value.values)?;
        params.value.shift = shift;
        let velocity_count =
            usize::try_from(reader.u64()?).map_err(|_| "affine velocity count overflow")?;
        if velocity_count != 0 && velocity_count != params.value.shape[0] {
            return Err("affine checkpoint velocity count mismatch".into());
        }
        let width = params.grad.len() / params.value.shape[0];
        let mut velocity = Vec::with_capacity(velocity_count);
        for _ in 0..velocity_count {
            let shift = reader.u32()?;
            if shift > 30 {
                return Err("affine velocity scale out of range".into());
            }
            let mut values = vec![0; width];
            reader.i32s(&mut values)?;
            velocity.push(Block {
                values,
                shape: vec![width],
                shift,
            });
        }
        params.velocity = velocity;
        Ok(())
    }
    fn product(&self, a: i128, b: i128) -> i128 {
        let x = a * b;
        match self.early {
            None => x,
            Some(s) => round(x, 60 - s) << (60 - s),
        }
    }
}

// Reuse the same connection map for the forward and its transpose.
struct Map {
    n: usize,
    c: usize,
    o: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    shape: Vec<usize>,
}
impl Map {
    fn new(x: &[usize], k: &[usize]) -> Self {
        let (h, w, kh, kw) = if k.len() == 2 {
            assert!(x.len() >= 2);
            assert_eq!(x[1..].iter().product::<usize>(), k[1]);
            (1, 1, 1, 1)
        } else {
            assert_eq!(x.len(), k.len());
            assert_eq!(x[1], k[1]);
            (x[2], x[3], k[2], k[3])
        };
        assert!(h >= kh && w >= kw);
        let mut shape = vec![x[0], k[0]];
        if k.len() == 4 {
            shape.extend([h - kh + 1, w - kw + 1])
        }
        Self {
            n: x[0],
            c: k[1],
            o: k[0],
            h,
            w,
            kh,
            kw,
            shape,
        }
    }
    fn each(&self, mut f: impl FnMut(usize, usize, usize)) {
        let mut y = 0;
        for n in 0..self.n {
            for o in 0..self.o {
                for r in 0..=self.h - self.kh {
                    for col in 0..=self.w - self.kw {
                        for c in 0..self.c {
                            for i in 0..self.kh {
                                for j in 0..self.kw {
                                    let x = ((n * self.c + c) * self.h + r + i) * self.w + col + j;
                                    let k = ((o * self.c + c) * self.kh + i) * self.kw + j;
                                    f(x, k, y);
                                }
                            }
                        }
                        y += 1;
                    }
                }
            }
        }
    }
}
impl Module for Affine {
    common!();
    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        let mut writer = crate::checkpoint::Writer::default();
        Self::save_params(&self.w, &mut writer);
        Self::save_params(&self.b, &mut writer);
        Ok(writer.0)
    }
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        let mut reader = crate::checkpoint::Reader::new(state);
        Self::load_params(&mut self.w, &mut reader)?;
        Self::load_params(&mut self.b, &mut reader)?;
        reader.finish()
    }
    fn forward_batch(&mut self, input: &Tensor) -> Tensor {
        check(input);
        let map = Map::new(&input.shape, &self.w.value.shape);
        let shared = Block::exact(input);
        let fast = if self.early.is_none() && self.w.value.shape.len() == 4 {
            shared
                .as_ref()
                .and_then(|x| conv_kernel::forward(&map, x, &self.w.value, &self.b.value))
        } else {
            None
        };
        let y = fast.unwrap_or_else(|| {
            let x = lift(input);
            let w = self.w.value.lift();
            let b = self.b.value.lift();
            let area: usize = map.shape[2..].iter().product();
            let mut y: Vec<_> = (0..map.n * map.o * area)
                .map(|i| b[i / area % map.o] << 30)
                .collect();
            map.each(|i, k, j| y[j] = y[j].saturating_add(self.product(x[i], w[k])));
            y
        });
        self.cache = Some(
            shared
                .map(Cache::Shared)
                .unwrap_or_else(|| Cache::Mixed(input.clone())),
        );
        Block::pack(&y, 60, &map.shape, self.p).tensor()
    }
    fn backward_batch(&mut self, g: &Tensor) -> Tensor {
        check(g);
        let cache = self.cache.as_ref().expect("forward before backward");
        let shape = match cache {
            Cache::Shared(b) => &b.shape,
            Cache::Mixed(t) => &t.shape,
        };
        let map = Map::new(shape, &self.w.value.shape);
        assert_eq!(map.shape, g.shape);
        let dy = lift(g);
        let fast = match cache {
            Cache::Shared(x) if self.early.is_none() && self.w.value.shape.len() == 4 => {
                Block::exact(g)
                    .and_then(|grad| conv_kernel::backward(&map, x, &self.w.value, &grad))
            }
            _ => None,
        };
        let (dx, dw) = fast.unwrap_or_else(|| {
            let x = match cache {
                Cache::Shared(b) => b.lift(),
                Cache::Mixed(t) => lift(t),
            };
            let w = self.w.value.lift();
            let mut dx = vec![0i128; x.len()];
            let mut dw = vec![0i128; w.len()];
            map.each(|i, k, j| {
                dx[i] = dx[i].saturating_add(self.product(dy[j], w[k]));
                dw[k] = dw[k].saturating_add(self.product(dy[j], x[i]));
            });
            (dx, dw)
        });
        for (a, b) in self.w.grad.iter_mut().zip(dw) {
            *a = a.saturating_add(b)
        }
        let area: usize = map.shape[2..].iter().product();
        for (j, v) in dy.into_iter().enumerate() {
            let b = &mut self.b.grad[j / area % map.o];
            *b = b.saturating_add(v << 30);
        }
        self.samples += map.n;
        Block::pack(&dx, 60, shape, self.p).tensor()
    }
    fn zero_grad(&mut self) {
        self.samples = 0;
        self.w.grad.fill(0);
        self.b.grad.fill(0);
    }
    fn update(&mut self, lr: u32) {
        self.w.step(self.samples, lr, self.momentum, self.p);
        self.b.step(self.samples, lr, self.momentum, self.p);
    }
}
