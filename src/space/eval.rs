//! Prepared rational-place evaluation plans (`EvaluationPlan<F>`) with
//! zero-allocation steady-state evaluation (`EvaluationWorkspace<F>`) and
//! exports to `gfm::dense::Matrix<F>` and `order_domain::eval::EvaluationTable<F>`.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use gfm::dense::Matrix;
use order_domain::eval::EvaluationTable;

use crate::error::Error;
use crate::geometry::{checked_mul, try_reserve_vec};
use crate::identity::{FieldToken, SpaceToken, assert_same_field, assert_same_space};
use crate::params::Limits;
use crate::place::{PlaceValue, RationalPlace};
use crate::space::coords::Coordinates;
use crate::space::rr::RiemannRochSpace;

/// Reusable scratch buffer for zero-allocation steady-state evaluation via
/// [`EvaluationPlan`] (`A4`).
pub struct EvaluationWorkspace<F: FieldBuffer> {
    packed_out: Vec<u8>,
    _marker: core::marker::PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> fmt::Debug for EvaluationWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvaluationWorkspace")
            .field("retained_bytes", &self.retained_bytes())
            .finish()
    }
}

impl<F: FieldBuffer> Default for EvaluationWorkspace<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: FieldBuffer> EvaluationWorkspace<F> {
    /// Create an empty reusable evaluation workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            packed_out: Vec::new(),
            _marker: core::marker::PhantomData,
        }
    }

    /// Pre-size the workspace for `point_count` evaluation points so subsequent
    /// [`EvaluationPlan::evaluate_into`] calls perform zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] if the
    /// buffer cannot be reserved.
    pub fn with_capacity(point_count: usize) -> Result<Self, Error> {
        let mut ws = Self::new();
        ws.ensure_points(point_count)?;
        Ok(ws)
    }

    /// Retained heap capacity in bytes.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.packed_out.capacity()
    }

    fn ensure_points(&mut self, point_count: usize) -> Result<(), Error> {
        let bytes = checked_mul(point_count, F::BYTES, "evaluation workspace bytes")?;
        if self.packed_out.capacity() < bytes {
            self.packed_out
                .try_reserve(bytes - self.packed_out.len())
                .map_err(|_| Error::ReserveFailed { bytes })?;
        }
        self.packed_out.resize(bytes, 0);
        Ok(())
    }
}

/// Prepared evaluation map `ev: L(G) -> Fq^N` at an ordered list of rational
/// places `[P_0, ..., P_{N-1}]`.
///
/// Precomputes the `dimension x point_count` basis evaluation rows in packed
/// canonical byte layout so `evaluate_into` / `evaluate_slice_into` run through
/// `fgf::ops::mul_add` with zero steady-state allocations (`A4`).
#[derive(Clone)]
pub struct EvaluationPlan<F: FieldBuffer> {
    field_token: FieldToken,
    space_token: SpaceToken,
    places: Vec<RationalPlace<F>>,
    dimension: usize,
    /// Basis-major scalar matrix: `basis_rows[b][p] = basis_b(P_p)`.
    basis_rows: Vec<Vec<Elem<F>>>,
    /// Packed canonical byte rows for SIMD `fgf::ops::mul_add` evaluation.
    packed_rows: Vec<Vec<u8>>,
}

impl<F: FieldBuffer> fmt::Debug for EvaluationPlan<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvaluationPlan")
            .field("dimension", &self.dimension)
            .field("point_count", &self.places.len())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> EvaluationPlan<F> {
    #[track_caller]
    pub(crate) fn new(
        space: &RiemannRochSpace<F>,
        places: Vec<RationalPlace<F>>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let field_token = space.field_token().clone();
        for p in &places {
            assert_same_field(
                "EvaluationPlan::new",
                &field_token,
                p.as_place().field_token(),
            );
        }
        let dim = space.dimension();
        let n_pts = places.len();
        limits.check_places(n_pts)?;
        let bytes = checked_mul(
            checked_mul(dim, n_pts, "evaluation plan matrix entries")?,
            F::BYTES,
            "evaluation plan bytes",
        )?;
        limits.check_workspace_bytes(bytes)?;

        let row_bytes = checked_mul(n_pts, F::BYTES, "evaluation row bytes")?;
        let mut basis_rows = try_reserve_vec(dim, "evaluation basis rows")?;
        let mut packed_rows = try_reserve_vec(dim, "evaluation packed rows")?;

        for b_fn in space.basis() {
            let mut row = try_reserve_vec(n_pts, "evaluation row")?;
            let mut packed = vec![0_u8; row_bytes];
            for (p_idx, place) in places.iter().enumerate() {
                match b_fn.evaluate_rational(place)? {
                    PlaceValue::Finite(val) => {
                        row.push(val);
                        F::encode(&mut packed[p_idx * F::BYTES..(p_idx + 1) * F::BYTES], val);
                    }
                    PlaceValue::Pole => {
                        return Err(Error::InvalidCurveParameters {
                            reason: "evaluation place is a pole of a Riemann-Roch basis function",
                        });
                    }
                }
            }
            basis_rows.push(row);
            packed_rows.push(packed);
        }

        Ok(Self {
            field_token,
            space_token: space.space_token().clone(),
            places,
            dimension: dim,
            basis_rows,
            packed_rows,
        })
    }

    /// Number of basis functions (`dim L(G)`).
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Number of evaluation places.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.places.len()
    }

    /// Ordered evaluation places `[P_0, ..., P_{N-1}]`.
    #[must_use]
    pub fn places(&self) -> &[RationalPlace<F>] {
        &self.places
    }

    /// Evaluate basis function `basis_index` across all places into `out` with
    /// zero heap allocations.
    ///
    /// # Panics
    ///
    /// Panics if `basis_index >= self.dimension()` or `out.len() != self.point_count()` (`E3`).
    #[track_caller]
    pub fn basis_values_into(&self, basis_index: usize, out: &mut [Elem<F>]) {
        assert!(
            basis_index < self.dimension,
            "EvaluationPlan::basis_values_into: basis index {basis_index} out of bounds for dimension {}",
            self.dimension
        );
        assert_eq!(
            out.len(),
            self.places.len(),
            "EvaluationPlan::basis_values_into: output slice len ({}) != point count ({})",
            out.len(),
            self.places.len()
        );
        out.copy_from_slice(&self.basis_rows[basis_index]);
    }

    /// Evaluate space-tagged [`Coordinates`] at every prepared place into `out`
    /// using `workspace`, performing zero steady-state allocations once
    /// `workspace` has capacity for `point_count()` points (`A4`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if `workspace` must grow and reservation
    /// fails.
    ///
    /// # Panics
    ///
    /// Panics before mutating `out` if `coords` belongs to a different space or
    /// `out.len() != self.point_count()` (`E3`).
    #[track_caller]
    pub fn evaluate_into(
        &self,
        coords: &Coordinates<F>,
        workspace: &mut EvaluationWorkspace<F>,
        out: &mut [Elem<F>],
    ) -> Result<(), Error> {
        assert_same_space(
            "EvaluationPlan::evaluate_into",
            &self.space_token,
            coords.space_token(),
        );
        self.evaluate_slice_into(coords.as_slice(), workspace, out)
    }

    /// Evaluate a raw coordinate slice `coords` (length `dimension()`) into
    /// `out` (length `point_count()`) with zero steady-state allocations (`A4`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if `workspace` must grow and reservation
    /// fails.
    ///
    /// # Panics
    ///
    /// Panics before mutating `out` if `coords.len() != self.dimension()` or
    /// `out.len() != self.point_count()` (`E3`).
    #[track_caller]
    pub fn evaluate_slice_into(
        &self,
        coords: &[Elem<F>],
        workspace: &mut EvaluationWorkspace<F>,
        out: &mut [Elem<F>],
    ) -> Result<(), Error> {
        assert_eq!(
            coords.len(),
            self.dimension,
            "EvaluationPlan::evaluate_slice_into: coords len ({}) != dimension ({})",
            coords.len(),
            self.dimension
        );
        assert_eq!(
            out.len(),
            self.places.len(),
            "EvaluationPlan::evaluate_slice_into: output len ({}) != point count ({})",
            out.len(),
            self.places.len()
        );
        let n_pts = self.places.len();
        if n_pts == 0 {
            return Ok(());
        }
        workspace.ensure_points(n_pts)?;
        let bytes = n_pts * F::BYTES;
        let acc = &mut workspace.packed_out[..bytes];
        acc.fill(0);
        for (row_bytes, &c) in self.packed_rows.iter().zip(coords.iter()) {
            if !c.is_zero() {
                ops::mul_add::<F>(acc, c, row_bytes);
            }
        }
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = F::decode(&acc[i * F::BYTES..(i + 1) * F::BYTES]);
        }
        Ok(())
    }

    /// Export the `dimension x point_count` evaluation matrix as a
    /// [`gfm::dense::Matrix`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] on matrix capacity overflow.
    pub fn to_matrix(&self) -> Result<Matrix<F>, Error> {
        let mut mat = Matrix::<F>::zeros(self.dimension, self.places.len())?;
        for (r, row) in self.basis_rows.iter().enumerate() {
            for (c, &val) in row.iter().enumerate() {
                if !val.is_zero() {
                    mat.set(r, c, val);
                }
            }
        }
        Ok(mat)
    }

    /// Export the basis-major 32-byte-pitched [`EvaluationTable`] for
    /// `order-domain` / `fengrao-engine` consumers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `dimension() == 0` or
    /// `point_count() == 0`, or [`Error::ResourceLimit`] / [`Error::ReserveFailed`].
    pub fn to_evaluation_table(&self, limits: Limits) -> Result<EvaluationTable<F>, Error> {
        if self.dimension == 0 || self.places.is_empty() {
            return Err(Error::InvalidCurveParameters {
                reason: "order-domain EvaluationTable requires positive dimension and point count",
            });
        }
        let slices: Vec<&[Elem<F>]> = self.basis_rows.iter().map(Vec::as_slice).collect();
        let od_limits = limits
            .to_order_domain()
            .with_max_horizon(self.dimension.max(limits.max_divisor_degree()));
        Ok(EvaluationTable::from_rows(&slices, od_limits)?)
    }

    /// Non-panicking check whether this plan belongs to `space`.
    #[must_use]
    pub fn belongs_to(&self, space: &RiemannRochSpace<F>) -> bool {
        self.field_token.same(space.field_token()) && self.space_token.same(space.space_token())
    }
}
