//! Additive coset fibres (`AdditiveFibres<F>`) grouping finite rational places
//! above each `x = alpha` for Hermitian, Norm–Trace, Suzuki, and Artin–Schreier
//! curves (`ag-codes` coset/fibre consumer seam).

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};

use crate::error::Error;
use crate::field::FunctionField;
use crate::params::Limits;
use crate::place::RationalPlace;

/// Ordered partition of finite rational places of a curve into fibres above
/// distinct base `x`-coordinates `alpha in Fq`.
///
/// Fibres are ordered canonically by `alpha.to_index()`, and places within each
/// fibre are ordered canonically by [`crate::place::PlaceKey`] (`X7`).
#[derive(Clone)]
pub struct AdditiveFibres<F: FieldBuffer> {
    base_xs: Vec<Elem<F>>,
    fibres: Vec<Vec<RationalPlace<F>>>,
}

impl<F: FieldBuffer> fmt::Debug for AdditiveFibres<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdditiveFibres")
            .field("fibre_count", &self.fibres.len())
            .field("total_places", &self.total_places())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> AdditiveFibres<F> {
    /// Group all finite rational places of `field` (enumerated lazily under
    /// `limits`) by their base `x`-coordinate `alpha in Fq`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`] if rational place enumeration exceeds
    /// `limits`.
    ///
    /// # Panics
    ///
    /// Never panics for valid fields.
    pub fn from_field(field: &FunctionField<F>, limits: Limits) -> Result<Self, Error> {
        let all = field.rational_places(limits)?;
        let mut base_xs: Vec<Elem<F>> = Vec::new();
        let mut fibres: Vec<Vec<RationalPlace<F>>> = Vec::new();
        for rp in all {
            let Some(alpha) = rp.x_coordinate() else {
                continue;
            };
            if base_xs.last() == Some(&alpha) {
                fibres
                    .last_mut()
                    .expect("parallel vectors have matching length")
                    .push(rp);
            } else {
                base_xs.push(alpha);
                fibres.push(alloc::vec![rp]);
            }
        }
        Ok(Self { base_xs, fibres })
    }

    /// Number of nonempty finite `x`-fibres.
    #[must_use]
    pub fn fibre_count(&self) -> usize {
        self.fibres.len()
    }

    /// Total number of finite rational places across all fibres.
    #[must_use]
    pub fn total_places(&self) -> usize {
        self.fibres.iter().map(Vec::len).sum()
    }

    /// Base `x`-coordinates `alpha_0, ..., alpha_{m - 1}` in canonical
    /// `to_index()` order.
    #[must_use]
    pub fn base_xs(&self) -> &[Elem<F>] {
        &self.base_xs
    }

    /// Rational places lying in fibre `index` (above `base_xs()[index]`).
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.fibre_count()` (`E3`).
    #[must_use]
    #[track_caller]
    pub fn fibre(&self, index: usize) -> &[RationalPlace<F>] {
        assert!(
            index < self.fibres.len(),
            "AdditiveFibres::fibre: index {index} out of bounds for {} fibres",
            self.fibres.len()
        );
        &self.fibres[index]
    }

    /// Look up the fibre above a specific `alpha in Fq`.
    #[must_use]
    pub fn fibre_above(&self, alpha: Elem<F>) -> Option<&[RationalPlace<F>]> {
        let key = alpha.to_index();
        self.base_xs
            .binary_search_by_key(&key, |x| x.to_index())
            .ok()
            .map(|idx| self.fibres[idx].as_slice())
    }

    /// Flatten all places across all fibres in canonical `PlaceKey` order.
    #[must_use]
    pub fn flatten(&self) -> Vec<RationalPlace<F>> {
        let mut out = Vec::with_capacity(self.total_places());
        for f in &self.fibres {
            out.extend(f.iter().cloned());
        }
        out
    }
}
