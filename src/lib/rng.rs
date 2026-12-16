//! XorShift64 — a fast, deterministic PRNG requiring no floating-point ops.
//!
//! Used for shuffle index generation during mini-batch training so that the
//! shuffling path is entirely integer-arithmetic, matching the spirit of the
//! dyadic training system.

/// A 64-bit XorShift PRNG.
///
/// Period: 2^{64} − 1 (all non-zero 64-bit states are visited).
/// Seed must be non-zero.
use std::cell::Cell;

#[derive(Clone, Copy)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    /// Create a new generator with the given seed.
    ///
    /// # Panics
    /// Panics if `seed == 0` (degenerate fixed point for XorShift).
    pub fn new(seed: u64) -> Self {
        assert!(seed != 0, "XorShift64 requires a non-zero seed");
        Self { state: seed }
    }

    /// State access for deterministic epoch-boundary checkpoints.
    pub fn state(&self) -> u64 {
        self.state
    }

    /// Restore a previously saved nonzero state.
    pub fn set_state(&mut self, state: u64) -> Result<(), &'static str> {
        if state == 0 {
            return Err("XorShift64 state must be nonzero");
        }
        self.state = state;
        Ok(())
    }

    /// Advance the state and return the next pseudo-random `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Return a uniform pseudo-random value in `[0, n)`.
    ///
    /// Uses rejection-free modular reduction (slight bias for large `n`,
    /// negligible for shuffle indices where `n ≪ 2⁶⁴`).
    #[inline]
    pub fn gen_range(&mut self, n: u32) -> u32 {
        (self.next_u64() % n as u64) as u32
    }
}

// ─── Thread-local XorShift64 RNG ─────────────────────────────────────────────

// Seeded with a Weyl-sequence constant — guaranteed non-zero.
thread_local! {
    static RNG: Cell<XorShift64> = Cell::new(XorShift64::new(1337));
}

/// Advance the thread-local XorShift64 state and return the next `u64`.
#[inline(always)]
pub fn rng_next() -> u64 {
    RNG.with(|c| {
        let mut x = c.get();
        let val = x.next_u64();
        c.set(x);
        val
    })
}

#[inline(always)]
pub fn rng_range(n: u32) -> u32 {
    RNG.with(|c| {
        let mut x = c.get();
        let val = x.gen_range(n);
        c.set(x);
        val
    })
}

/// Run a sequence of draws against one local copy of the thread-local PRNG.
///
/// This removes repeated TLS Cell loads/stores from arithmetic hot loops while
/// preserving the exact XorShift64 draw order. The closure MUST draw only via
/// its provided state (and must not call rng_next/rng_range or nest this scope).
/// The guard commits consumed draws even if the closure unwinds.
#[inline]
pub(crate) fn with_rng_state<R>(f: impl FnOnce(&mut XorShift64) -> R) -> R {
    struct CommitOnDrop<'a> {
        cell: &'a Cell<XorShift64>,
        local: XorShift64,
    }
    impl Drop for CommitOnDrop<'_> {
        fn drop(&mut self) {
            self.cell.set(self.local);
        }
    }

    RNG.with(|cell| {
        let mut state = CommitOnDrop {
            cell,
            local: cell.get(),
        };
        f(&mut state.local)
    })
}

/// Run with an independent thread-local stream, restoring the caller's
/// exact state on return or unwind. Draws inside `f` use the usual RNG API.
pub fn with_rng_seed<R>(seed: u64, f: impl FnOnce() -> R) -> R {
    struct Restore(XorShift64);
    impl Drop for Restore {
        fn drop(&mut self) {
            RNG.set(self.0);
        }
    }
    let _restore = Restore(RNG.replace(XorShift64::new(seed)));
    f()
}

/// Seed the thread-local RNG.  Call this at the start of each thread if you
/// need reproducible stochastic rounding (e.g. in tests).
pub fn seed_rng(s: u64) {
    assert!(s != 0, "XorShift64 requires a non-zero seed");
    RNG.with(|c| {
        let mut rng = c.get();
        rng.state = s;
        c.set(rng);
        rng
    });
}

/// Read/restore the thread-local arithmetic-rounding stream at a safe boundary.
pub fn rng_state() -> u64 {
    RNG.with(|cell| cell.get().state())
}

pub fn restore_rng_state(state: u64) -> Result<(), &'static str> {
    RNG.with(|cell| {
        let mut rng = cell.get();
        rng.set_state(state)?;
        cell.set(rng);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_zero_output() {
        let mut rng = XorShift64::new(1);
        let mut saw_nonzero = false;
        for _ in 0..100 {
            if rng.next_u64() != 0 {
                saw_nonzero = true;
                break;
            }
        }
        assert!(saw_nonzero);
    }

    #[test]
    fn gen_range_in_bounds() {
        let mut rng = XorShift64::new(42);
        for _ in 0..1000 {
            let v = rng.gen_range(10);
            assert!(v < 10);
        }
    }

    #[test]
    fn scoped_rng_matches_tls_draws_and_the_following_state() {
        seed_rng(0x1234_5678);
        let expected: Vec<_> = (0..1024).map(|_| rng_next()).collect();
        let next_expected = rng_next();
        seed_rng(0x1234_5678);
        let actual = with_rng_state(|rng| (0..1024).map(|_| rng.next_u64()).collect::<Vec<_>>());
        assert_eq!(actual, expected);
        assert_eq!(rng_next(), next_expected);
    }

    #[test]
    fn scoped_rng_commits_draws_on_unwind() {
        seed_rng(0x1234_5678);
        let _ = rng_next();
        let next_expected = rng_next();
        seed_rng(0x1234_5678);
        let panic_result = std::panic::catch_unwind(|| {
            with_rng_state(|rng| {
                let _ = rng.next_u64();
                panic!("intentional panic after drawing");
            });
        });
        assert!(panic_result.is_err());
        assert_eq!(rng_next(), next_expected);
    }

    #[test]
    #[should_panic]
    fn zero_seed_panics() {
        XorShift64::new(0);
    }

    #[test]
    fn thread_rng_state_roundtrips_for_checkpoints() {
        seed_rng(0x1234_5678);
        let _ = rng_next();
        let saved = rng_state();
        let expected = rng_next();
        restore_rng_state(saved).unwrap();
        assert_eq!(rng_next(), expected);
        assert!(restore_rng_state(0).is_err());
    }
}
