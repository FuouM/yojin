//! Memory plans: what a model may take before it loads. A bound is the
//! runtime's base ([`base_memory`]) + the model's weights + a pool factor x
//! the graph's peak live memory ([`crate::memory::Graph::peak_live`]); the
//! factor is the allocator's overhead over the live tensors, measured per
//! backend and model family ([`crate::calibrate`]) and kept by the app.

use std::path::PathBuf;

use anyhow::Result;
use serde::Serialize;

use crate::runtime::Backend;

/// Memory a model needs beyond its weights and pools: the GPU context,
/// staging buffers and allocator slack. WebGPU holds more (Dawn's staging
/// buffers and the shader caches of every session).
pub fn base_memory(backend: Backend) -> u64 {
    const MIB: u64 = 1024 * 1024;
    if backend == Backend::Webgpu { 768 * MIB } else { 512 * MIB }
}

/// Context of a model load the memory plan refused: the model does not fit
/// the job's budget even in its smallest plan. Callers report it like a
/// memory-guard trip (`err.is::<DoesNotFit>()`).
#[derive(Debug)]
pub struct DoesNotFit(pub PathBuf);

impl std::fmt::Display for DoesNotFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: does not fit in memory", self.0.display())
    }
}

/// What an allocator holds over the peak live memory, as the ratio `num / den`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Factor {
    pub num: u64,
    pub den: u64,
}

impl Factor {
    pub const fn new(num: u64, den: u64) -> Self {
        Self { num, den }
    }

    /// The pool `bytes` of live memory take.
    pub fn apply(self, bytes: u64) -> u64 {
        (u128::from(bytes) * u128::from(self.num) / u128::from(self.den.max(1))) as u64
    }

    /// The live memory whose pool fits in `pool` bytes (the inverse of [`Self::apply`]).
    pub fn live_within(self, pool: u64) -> u64 {
        (u128::from(pool) * u128::from(self.den) / u128::from(self.num.max(1))) as u64
    }
}

/// A model's bound: [`base_memory`] + `weights` + `factor` x `live`.
pub fn bound(backend: Backend, weights: u64, live: u64, factor: Factor) -> u64 {
    base_memory(backend) + weights + factor.apply(live)
}

/// The largest size `n` in `1..=max` (batch, rows) whose `bound(n)` fits
/// `budget` bytes, with that bound; `None` when not even 1 fits. Searches
/// downwards, so the first fit is the largest.
pub fn largest_fitting(max: usize, budget: u64, bound: impl Fn(usize) -> Result<u64>) -> Result<Option<(usize, u64)>> {
    for n in (1..=max).rev() {
        let b = bound(n)?;
        if b <= budget {
            return Ok(Some((n, b)));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_and_fit() {
        let f = Factor::new(9, 2);
        assert_eq!(f.apply(100), 450);
        assert_eq!(f.live_within(450), 100);
        let mib = 1024 * 1024;
        assert_eq!(bound(Backend::Cpu, 10, 100, f), 512 * mib + 460);
        let fit = largest_fitting(4, 250, |n| Ok(n as u64 * 100)).unwrap();
        assert_eq!(fit, Some((2, 200)));
        assert_eq!(largest_fitting(4, 50, |n| Ok(n as u64 * 100)).unwrap(), None);
    }
}
