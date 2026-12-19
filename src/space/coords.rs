//! Space-tagged coordinate vectors (`Coordinates<F>`) over `Fq`.

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};

use crate::identity::{SpaceToken, assert_same_space};

/// A coordinate vector `(c_0, ..., c_{ell - 1}) in Fq^ell` tagged with the
/// provenance of its owning [`crate::space::RiemannRochSpace`].
///
/// Operations combining coordinates from unrelated spaces panic before
/// mutation (`E3`).
#[derive(Clone)]
pub struct Coordinates<F: FieldBuffer> {
    space_token: SpaceToken,
    values: Vec<Elem<F>>,
}

impl<F: FieldBuffer> fmt::Debug for Coordinates<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Coordinates")
            .field("len", &self.values.len())
            .field("values", &self.values)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> PartialEq for Coordinates<F> {
    fn eq(&self, other: &Self) -> bool {
        self.space_token.same(&other.space_token) && self.values == other.values
    }
}

impl<F: FieldBuffer> Eq for Coordinates<F> {}

impl<F: FieldBuffer> Coordinates<F> {
    pub(crate) fn new(space_token: SpaceToken, values: Vec<Elem<F>>) -> Self {
        Self {
            space_token,
            values,
        }
    }

    pub(crate) fn space_token(&self) -> &SpaceToken {
        &self.space_token
    }

    /// Coordinate slice `&[Elem<F>]` of length `dimension()`.
    #[must_use]
    pub fn as_slice(&self) -> &[Elem<F>] {
        &self.values
    }

    /// Length of this coordinate vector.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether this coordinate vector belongs to a zero-dimensional space.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Whether every coordinate is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.values.iter().all(|c| c.is_zero())
    }

    /// Whether `self` and `other` belong to the same Riemann–Roch space.
    #[must_use]
    pub fn same_space(&self, other: &Self) -> bool {
        self.space_token.same(&other.space_token)
    }

    /// Add two coordinate vectors from the same space.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different spaces (`E3`).
    #[must_use]
    #[track_caller]
    pub fn add(&self, rhs: &Self) -> Self {
        assert_same_space("Coordinates::add", &self.space_token, &rhs.space_token);
        let values = self
            .values
            .iter()
            .zip(rhs.values.iter())
            .map(|(a, b)| a.add(*b))
            .collect();
        Self {
            space_token: self.space_token.clone(),
            values,
        }
    }

    /// Subtract two coordinate vectors from the same space.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different spaces (`E3`).
    #[must_use]
    #[track_caller]
    pub fn sub(&self, rhs: &Self) -> Self {
        assert_same_space("Coordinates::sub", &self.space_token, &rhs.space_token);
        let values = self
            .values
            .iter()
            .zip(rhs.values.iter())
            .map(|(a, b)| a.sub(*b))
            .collect();
        Self {
            space_token: self.space_token.clone(),
            values,
        }
    }

    /// Scale by `scalar in Fq`.
    #[must_use]
    pub fn scale(&self, scalar: Elem<F>) -> Self {
        let values = self.values.iter().map(|a| a.mul(scalar)).collect();
        Self {
            space_token: self.space_token.clone(),
            values,
        }
    }
}
