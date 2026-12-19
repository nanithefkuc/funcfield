//! Canonical deterministic place ordering keys (`X7`).
//!
//! Within a function field presentation, places are totally ordered by:
//! 1. Finite base primes before infinite places;
//!    - degree-1 finite prime `x - alpha` ordered by `(1, [alpha.to_index()])`
//!      (explicitly `idx(alpha)`, never `idx(-alpha)`);
//!    - degree-`d >= 2` monic irreducible `p(x)` ordered by
//!      `(d, [p_0.to_index(), ..., p_{d-1}.to_index()])`.
//! 2. Within a fibre: `(residue_degree f, gens_if_f1, ramification_index e,
//!    normalized_prime_rref)`.
//!    - For `f == 1`, `gens_if_f1` encodes each presentation generator value as
//!      `GenValueKey::Finite(val.to_index())` before `GenValueKey::Pole(order)`.
//!    - For recursive towers, parent branch keys precede child branch keys.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::algebra::poly_index_key;

/// Base locus on `P^1_x` over which a place lies.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum BasePrimeKey {
    /// Finite monic irreducible `p(x)`: degree 1 uses `[alpha.to_index()]`
    /// where `p(x) = x - alpha`; degree `>= 2` uses `[p_0.to_index(), ...]`.
    Finite { degree: usize, coeffs: Vec<u128> },
    /// The infinite place `(1/x)` of `P^1_x`.
    Infinite,
}

impl BasePrimeKey {
    pub(crate) fn from_rational_x<F: FieldBuffer>(alpha: Elem<F>) -> Self {
        Self::Finite {
            degree: 1,
            coeffs: alloc::vec![alpha.to_index()],
        }
    }

    pub(crate) fn from_monic_prime<F: FieldBuffer>(prime: &Polynomial<F>) -> Self {
        let deg = prime.degree().unwrap_or(0);
        if deg == 1 {
            // prime = x + c_0 = x - alpha  =>  alpha = -c_0.
            let alpha = prime.coefficient(0).neg();
            Self::from_rational_x(alpha)
        } else {
            Self::Finite {
                degree: deg,
                coeffs: poly_index_key(prime),
            }
        }
    }
}

/// Canonical generator value encoding for rational branches (`f == 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum GenValueKey {
    /// Regular finite residue value ordered by `FieldElem::to_index()`.
    Finite(u128),
    /// Pole ordered by positive pole order.
    Pole(u64),
}

/// Deterministic canonical sort key of a place within its owning presentation.
///
/// Two places in the same field compare equal iff their `PlaceKey`s are equal.
/// Ordering is presentation-relative and independent of pointer addresses,
/// hash iteration, discovery order, or SIMD tier (`X7`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlaceKey {
    pub(crate) base: BasePrimeKey,
    pub(crate) residue_degree: usize,
    pub(crate) rational_generators: Vec<GenValueKey>,
    pub(crate) ramification_index: usize,
    pub(crate) branch_rref: Vec<u128>,
}

impl PlaceKey {
    /// Whether this key lies over a finite base prime (as opposed to `1/x`).
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        matches!(self.base, BasePrimeKey::Finite { .. })
    }

    /// Whether this key lies over infinity `(1/x)`.
    #[must_use]
    pub const fn is_infinite(&self) -> bool {
        matches!(self.base, BasePrimeKey::Infinite)
    }

    /// Total degree `[kappa(P) : Fq] = deg(base_prime) * residue_degree`.
    #[must_use]
    pub const fn place_degree(&self) -> usize {
        let base_deg = match self.base {
            BasePrimeKey::Finite { degree, .. } => degree,
            BasePrimeKey::Infinite => 1,
        };
        base_deg * self.residue_degree
    }
}
