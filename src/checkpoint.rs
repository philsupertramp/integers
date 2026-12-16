//! Small, versioned little-endian state codec for epoch-boundary checkpoints.
//! Checkpoints are trusted local artifacts; lengths are still validated.
#[derive(Default)]
pub struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    pub fn u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    pub fn i32(&mut self, value: i32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    pub fn i128(&mut self, value: i128) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    pub fn f32(&mut self, value: f32) {
        self.u32(value.to_bits());
    }
    pub fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }
    pub fn bytes(&mut self, values: &[u8]) {
        self.u64(values.len() as u64);
        self.0.extend_from_slice(values);
    }
    pub fn tensor(&mut self, tensor: &crate::dyadic::Tensor) {
        self.u64(tensor.shape.len() as u64);
        for &dim in &tensor.shape {
            self.u64(dim as u64);
        }
        self.u64(tensor.data.len() as u64);
        for value in &tensor.data {
            self.i32(value.v);
            self.u32(value.s);
        }
    }
    pub fn i32s(&mut self, values: &[i32]) {
        self.u64(values.len() as u64);
        for &value in values {
            self.i32(value);
        }
    }
    pub fn i128s(&mut self, values: &[i128]) {
        self.u64(values.len() as u64);
        for &value in values {
            self.i128(value);
        }
    }
    pub fn f32s(&mut self, values: &[f32]) {
        self.u64(values.len() as u64);
        for &value in values {
            self.f32(value);
        }
    }
    pub fn f64s(&mut self, values: &[f64]) {
        self.u64(values.len() as u64);
        for &value in values {
            self.f64(value);
        }
    }
}

pub struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }
    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let end = self
            .offset
            .checked_add(N)
            .ok_or("checkpoint offset overflow")?;
        let slice = self
            .bytes
            .get(self.offset..end)
            .ok_or("truncated checkpoint")?;
        self.offset = end;
        Ok(slice.try_into().expect("fixed length"))
    }
    pub fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    pub fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    pub fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take()?))
    }
    pub fn i128(&mut self) -> Result<i128, String> {
        Ok(i128::from_le_bytes(self.take()?))
    }
    pub fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    pub fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    pub fn expect_len(&mut self, expected: usize) -> Result<(), String> {
        let actual = usize::try_from(self.u64()?).map_err(|_| "checkpoint length overflow")?;
        if actual != expected {
            return Err(format!(
                "checkpoint length {actual} does not match expected {expected}"
            ));
        }
        Ok(())
    }
    pub fn blob(&mut self) -> Result<&'a [u8], String> {
        let len = usize::try_from(self.u64()?).map_err(|_| "checkpoint blob length overflow")?;
        let end = self
            .offset
            .checked_add(len)
            .ok_or("checkpoint offset overflow")?;
        let blob = self
            .bytes
            .get(self.offset..end)
            .ok_or("truncated checkpoint blob")?;
        self.offset = end;
        Ok(blob)
    }
    pub fn tensor(&mut self, tensor: &mut crate::dyadic::Tensor) -> Result<(), String> {
        self.expect_len(tensor.shape.len())?;
        for &dim in &tensor.shape {
            if self.u64()? != dim as u64 {
                return Err("checkpoint tensor shape mismatch".into());
            }
        }
        self.expect_len(tensor.data.len())?;
        for value in &mut tensor.data {
            value.v = self.i32()?;
            value.s = self.u32()?;
            if value.s > 30 {
                return Err("checkpoint tensor scale exceeds supported range".into());
            }
        }
        Ok(())
    }
    pub fn i32s(&mut self, values: &mut [i32]) -> Result<(), String> {
        self.expect_len(values.len())?;
        for value in values {
            *value = self.i32()?;
        }
        Ok(())
    }
    pub fn i128s(&mut self, values: &mut [i128]) -> Result<(), String> {
        self.expect_len(values.len())?;
        for value in values {
            *value = self.i128()?;
        }
        Ok(())
    }
    pub fn f32s(&mut self, values: &mut [f32]) -> Result<(), String> {
        self.expect_len(values.len())?;
        for value in values {
            *value = self.f32()?;
        }
        Ok(())
    }
    pub fn f64s(&mut self, values: &mut [f64]) -> Result<(), String> {
        self.expect_len(values.len())?;
        for value in values {
            *value = self.f64()?;
        }
        Ok(())
    }
    pub fn finish(self) -> Result<(), String> {
        if self.offset == self.bytes.len() {
            Ok(())
        } else {
            Err("trailing checkpoint bytes".into())
        }
    }
}
