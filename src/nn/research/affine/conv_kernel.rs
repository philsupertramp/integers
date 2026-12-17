//! Exact shared-scale convolution reductions. The wide connection traversal
//! remains the fallback if a bound cannot exclude saturation or the input
//! cannot be represented at one scale without rounding.
use super::{Block, Map};

fn peak(block: &Block) -> u128 {
    block
        .values
        .iter()
        .map(|x| u128::from(x.unsigned_abs()))
        .max()
        .unwrap_or(0)
}

fn fits_q60(bound: u128, shift: u32, bias: u128) -> bool {
    bound <= ((i128::MAX as u128 - bias) >> shift)
}

// Each visit applies one scalar kernel coefficient across an entire contiguous
// row of outputs. This geometry is shared by the forward and transpose.
fn rows(map: &Map, mut visit: impl FnMut(usize, usize, usize)) {
    let oh = map.h - map.kh + 1;
    let ow = map.w - map.kw + 1;
    for n in 0..map.n {
        for o in 0..map.o {
            let output = (n * map.o + o) * oh * ow;
            for c in 0..map.c {
                let input = (n * map.c + c) * map.h * map.w;
                let kernel = (o * map.c + c) * map.kh * map.kw;
                for kh in 0..map.kh {
                    for kw in 0..map.kw {
                        for row in 0..oh {
                            visit(
                                input + (row + kh) * map.w + kw,
                                kernel + kh * map.kw + kw,
                                output + row * ow,
                            );
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn forward(map: &Map, x: &Block, w: &Block, b: &Block) -> Option<Vec<i128>> {
    let shift = 60 - x.shift - w.shift;
    let bias_shift = 60 - b.shift;
    let bound = peak(x) * peak(w) * (map.c * map.kh * map.kw) as u128;
    if bound > i64::MAX as u128 || !fits_q60(bound, shift, peak(b) << bias_shift) {
        return None;
    }

    let area = map.shape[2] * map.shape[3];
    let ow = map.shape[3];
    let mut output = vec![0i64; map.n * map.o * area];
    rows(map, |i, k, j| {
        let weight = i64::from(w.values[k]);
        for (sum, &input) in output[j..j + ow].iter_mut().zip(&x.values[i..i + ow]) {
            *sum += weight * i64::from(input);
        }
    });
    Some(
        output
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                (i128::from(v) << shift) + (i128::from(b.values[i / area % map.o]) << bias_shift)
            })
            .collect(),
    )
}

pub(super) fn backward(
    map: &Map,
    x: &Block,
    w: &Block,
    dy: &Block,
) -> Option<(Vec<i128>, Vec<i128>)> {
    let dx_shift = 60 - dy.shift - w.shift;
    let dw_shift = 60 - dy.shift - x.shift;
    let peak_dy = peak(dy);
    // At most one output position contributes to a given input position for
    // each output channel and kernel offset. Each weight sees all output sites.
    let dx_bound = peak_dy * peak(w) * (map.o * map.kh * map.kw) as u128;
    let dw_product = peak_dy * peak(x);
    let dw_bound = dw_product * (map.n * map.shape[2] * map.shape[3]) as u128;
    if dx_bound > i64::MAX as u128
        || !fits_q60(dx_bound, dx_shift, 0)
        || !fits_q60(dw_bound, dw_shift, 0)
    {
        return None;
    }
    let ow = map.shape[3];
    // A weight-gradient row may exceed i64 as a whole. Bound each partial
    // dot product, then sum the partials in i128 without rounding.
    let chunk = ((i64::MAX as u128 / dw_product.max(1)).min(ow as u128)) as usize;
    let mut dx = vec![0i64; x.values.len()];
    let mut dw = vec![0i128; w.values.len()];
    rows(map, |i, k, j| {
        let weight = i64::from(w.values[k]);
        let inputs = x.values[i..i + ow].chunks(chunk);
        let gradients = dy.values[j..j + ow].chunks(chunk);
        let dx_parts = dx[i..i + ow].chunks_mut(chunk);
        for ((inputs, gradients), dx) in inputs.zip(gradients).zip(dx_parts) {
            let mut dot = 0i64;
            for ((dx, &input), &g) in dx.iter_mut().zip(inputs).zip(gradients) {
                let g = i64::from(g);
                *dx += weight * g;
                dot += i64::from(input) * g;
            }
            dw[k] += i128::from(dot);
        }
    });
    for value in &mut dw {
        *value <<= dw_shift;
    }
    Some((
        dx.into_iter()
            .map(|value| i128::from(value) << dx_shift)
            .collect(),
        dw,
    ))
}
