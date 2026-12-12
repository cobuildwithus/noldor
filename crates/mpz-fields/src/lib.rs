//! Ferret uses a second GF(2^128) multiplier that lacks an ARM backend.
//! Keep MPZ's original types and arithmetic. Only the two Field methods
//! used by this pinned consumer need to be in scope, so the inner product
//! can share the PMULL path in clmul without vendoring MPZ.

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
pub use upstream::*;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub use arm::*;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod arm {
    use upstream::gf2_128::Gf2_128;
    pub use upstream::{ExtensionField, gf2, gf2_128};

    pub trait Field: Sized {
        fn zero() -> Self;
        fn inner_product(a: &[Self], b: &[Self]) -> Self;
    }

    impl Field for Gf2_128 {
        #[inline]
        fn zero() -> Self {
            Self::new(0)
        }

        #[inline]
        fn inner_product(a: &[Self], b: &[Self]) -> Self {
            // Both use little-endian coefficients and the same GCM polynomial.
            // Check layout and alignment at compile time and avoid temporary arrays.
            clmul::try_inner_product(zerocopy::transmute_ref!(a), zerocopy::transmute_ref!(b))
                .map(Self::new)
                .unwrap_or_else(|| <Self as upstream::Field>::inner_product(a, b))
        }
    }
}
