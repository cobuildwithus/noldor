//! Stable Rust PMULL for the operations MPZ uses. Its pinned ARM backend
//! still requires the removed stdsimd feature. Retire this patch once MPZ
//! enables runtime ARM dispatch on stable.

#[cfg(all(target_arch = "aarch64", not(clmul_force_soft)))]
pub use arm::Clmul;
#[cfg(any(not(target_arch = "aarch64"), clmul_force_soft))]
pub use upstream::Clmul;

/// Batch the Ferret dot product when PMULL is available. Otherwise the
/// caller uses the original field implementation.
#[cfg(target_arch = "aarch64")]
pub fn try_inner_product(a: &[u128], b: &[u128]) -> Option<u128> {
    assert_eq!(a.len(), b.len());
    #[cfg(not(clmul_force_soft))]
    if std::arch::is_aarch64_feature_detected!("aes") {
        // SAFETY: the runtime feature check includes PMULL.
        return Some(unsafe { arm::inner_product(a, b) });
    }
    None
}

#[cfg(all(target_arch = "aarch64", not(clmul_force_soft)))]
mod arm {
    use std::arch::{aarch64::vmull_p64, is_aarch64_feature_detected};

    #[derive(Clone, Copy)]
    pub struct Clmul(u128);

    impl From<Clmul> for [u8; 16] {
        #[inline]
        fn from(value: Clmul) -> Self {
            value.0.to_le_bytes()
        }
    }

    impl Clmul {
        #[inline]
        pub fn new(bytes: &[u8; 16]) -> Self {
            Self(u128::from_le_bytes(*bytes))
        }

        #[inline]
        pub fn clmul(self, other: Self) -> (Self, Self) {
            if is_aarch64_feature_detected!("aes") {
                // SAFETY: Rust's AArch64 aes feature includes PMULL.
                unsafe { product(self.0, other.0) }
            } else {
                let a = upstream::Clmul::new(&self.into());
                let b = upstream::Clmul::new(&other.into());
                let (lo, hi) = a.clmul(b);
                (Self::new(&lo.into()), Self::new(&hi.into()))
            }
        }

        #[inline]
        pub fn reduce_gcm(lo: Self, hi: Self) -> Self {
            // x^128 = 1 + x + x^2 + x^7. Fold the high half and its
            // (at most seven) overflow bits without data-dependent branches.
            let overflow = (hi.0 >> 127) ^ (hi.0 >> 126) ^ (hi.0 >> 121);
            let h = hi.0 ^ overflow;
            Self(lo.0 ^ h ^ (h << 1) ^ (h << 2) ^ (h << 7))
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn terms(a: u128, b: u128) -> (u128, u128, u128) {
        let (a0, a1) = (a as u64, (a >> 64) as u64);
        let (b0, b1) = (b as u64, (b >> 64) as u64);
        let lo = vmull_p64(a0, b0);
        let hi = vmull_p64(a1, b1);
        let cross = vmull_p64(a0, b1) ^ vmull_p64(a1, b0);
        (lo, hi, cross)
    }

    #[inline]
    fn combine(lo: u128, hi: u128, cross: u128) -> (Clmul, Clmul) {
        (Clmul(lo ^ (cross << 64)), Clmul(hi ^ (cross >> 64)))
    }

    #[inline]
    #[target_feature(enable = "aes")]
    fn product(a: u128, b: u128) -> (Clmul, Clmul) {
        let (lo, hi, cross) = terms(a, b);
        combine(lo, hi, cross)
    }

    #[target_feature(enable = "aes")]
    pub(super) fn inner_product(a: &[u128], b: &[u128]) -> u128 {
        use std::arch::aarch64::{
            vdupq_n_u64, veorq_u64, vreinterpretq_p128_u64, vreinterpretq_u64_p128,
        };
        // Keep all partial sums in vector registers. XOR is linear, so
        // combine the cross terms and reduce just once per batch.
        let mut lo = vdupq_n_u64(0);
        let mut hi = lo;
        let mut cross = lo;
        for (&x, &y) in a.iter().zip(b) {
            let (l, h, c) = terms(x, y);
            lo = veorq_u64(lo, vreinterpretq_u64_p128(l));
            hi = veorq_u64(hi, vreinterpretq_u64_p128(h));
            cross = veorq_u64(cross, vreinterpretq_u64_p128(c));
        }
        let (lo, hi) = combine(
            vreinterpretq_p128_u64(lo),
            vreinterpretq_p128_u64(hi),
            vreinterpretq_p128_u64(cross),
        );
        Clmul::reduce_gcm(lo, hi).0
    }
}
