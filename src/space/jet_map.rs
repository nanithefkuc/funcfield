//! Local jet evaluation map (`LocalJetMap<F>`) from a Riemann–Roch space
//! `L(G)` into truncated Laurent jets at a rational place, supporting exact
//! injectivity precision and inverse reconstruction (`from_jet`).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::{Matrix, Ple};

use crate::algebra::solve_linear;
use crate::error::Error;
use crate::geometry::{checked_add_i64, try_reserve_vec};
use crate::identity::{SpaceToken, assert_same_space};
use crate::params::Limits;
use crate::place::{ExpansionWorkspace, LaurentJet, LocalParameter, Valuation};
use crate::space::coords::Coordinates;
use crate::space::rr::RiemannRochSpace;

/// Linear map expanding elements of a [`RiemannRochSpace`] into truncated
/// Laurent jets at a rational place `param.place()`.
///
/// Precomputes the exact injective cutoff `injective_precision()` at which the
/// jet map `L(G) -> Fq((t_P)) / (t_P^N)` is injective, enabling exact inverse
/// recovery via [`Self::from_jet`] for downstream curve interpolation and
/// list-decoding engines (`gs-engine`).
#[derive(Clone)]
pub struct LocalJetMap<F: FieldBuffer> {
    space_token: SpaceToken,
    param: LocalParameter<F>,
    dimension: usize,
    /// Common minimum exponent `start <= min_m v_P(b_m)`.
    start: i64,
    /// Smallest cutoff `N >= start` at which the map `L(G) -> [start, N)` has
    /// full column rank `dimension`.
    injective_cutoff: i64,
    /// Precomputed basis jet coefficients over `[start, injective_cutoff)`:
    /// `basis_jets[m][k]` is coeff of `t_P^{start + k}` in `basis[m]`.
    basis_jets: Vec<Vec<Elem<F>>>,
    /// `span x dimension` matrix whose columns are `basis_jets[m]` for `from_jet`.
    jet_matrix: Matrix<F>,
}

impl<F: FieldBuffer> fmt::Debug for LocalJetMap<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalJetMap")
            .field("dimension", &self.dimension)
            .field("start", &self.start)
            .field("injective_cutoff", &self.injective_cutoff)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> LocalJetMap<F> {
    pub(crate) fn new(
        space: &RiemannRochSpace<F>,
        param: LocalParameter<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let dim = space.dimension();
        if dim == 0 {
            return Ok(Self {
                space_token: space.space_token().clone(),
                param,
                dimension: 0,
                start: 0,
                injective_cutoff: 0,
                basis_jets: Vec::new(),
                jet_matrix: Matrix::<F>::zeros(0, 0)?,
            });
        }

        let place = param.place().as_place();
        // Determine common minimum valuation start = min_m v_P(b_m).
        let mut min_v = i64::MAX;
        for b in space.basis() {
            if let Valuation::Finite(v) = b.valuation(place)? {
                min_v = min_v.min(v);
            }
        }
        if min_v == i64::MAX {
            min_v = 0;
        }
        let start = min_v;

        // Grow cutoff until the jet matrix has full column rank `dim`.
        // Note: on a curve, any nonzero f in L(G) satisfies v_P(f) <= deg(G) + v_P(G)
        // (and generically deg(G) - sum_{Q != P} ...), so starting at
        // span = max(dim, deg(G) - start + 2) reaches injectivity immediately!
        let deg_g = space.divisor().degree()?;
        let init_span = usize::try_from((deg_g + 2 - start).max(i64::try_from(dim).unwrap_or(1)))
            .unwrap_or(dim)
            .max(dim);
        let mut span = init_span;
        let mut ws = ExpansionWorkspace::new();

        loop {
            limits.check_precision(span)?;
            let cutoff = checked_add_i64(
                start,
                crate::geometry::to_i64_checked(span, "local jet map cutoff")?,
                "local jet map cutoff",
            )?;
            let mut basis_jets = try_reserve_vec(dim, "local jet map basis")?;
            let mut mat = Matrix::<F>::zeros(span, dim)?;
            for (col, b_fn) in space.basis().iter().enumerate() {
                let mut row = vec![Elem::<F>::ZERO; span];
                b_fn.expand_window_into(&param, start, cutoff, &mut ws, &mut row)?;
                for (r, &v) in row.iter().enumerate() {
                    if !v.is_zero() {
                        mat.set(r, col, v);
                    }
                }
                basis_jets.push(row);
            }
            let ple = Ple::decompose(mat.clone());
            if ple.rank() == dim {
                // Shrink to the minimal prefix `min_span` achieving full rank `dim`!
                let mut min_span = dim;
                while min_span < span {
                    let mut prefix = Matrix::<F>::zeros(min_span, dim)?;
                    for (c, col_jets) in basis_jets.iter().enumerate() {
                        for (r, &v) in col_jets.iter().enumerate().take(min_span) {
                            if !v.is_zero() {
                                prefix.set(r, c, v);
                            }
                        }
                    }
                    if Ple::decompose(prefix).rank() == dim {
                        break;
                    }
                    min_span += 1;
                }
                let final_cutoff = checked_add_i64(
                    start,
                    i64::try_from(min_span).unwrap_or(0),
                    "minimal injective cutoff",
                )?;
                let mut trimmed_jets = try_reserve_vec(dim, "trimmed local jets")?;
                let mut final_mat = Matrix::<F>::zeros(min_span, dim)?;
                for (col, mut bj) in basis_jets.into_iter().enumerate() {
                    bj.truncate(min_span);
                    for (r, &v) in bj.iter().enumerate() {
                        if !v.is_zero() {
                            final_mat.set(r, col, v);
                        }
                    }
                    trimmed_jets.push(bj);
                }
                return Ok(Self {
                    space_token: space.space_token().clone(),
                    param,
                    dimension: dim,
                    start,
                    injective_cutoff: final_cutoff,
                    basis_jets: trimmed_jets,
                    jet_matrix: final_mat,
                });
            }
            span = span.saturating_mul(2).max(span + 4);
        }
    }

    /// Local parameter `t_P` used by this jet map.
    #[must_use]
    pub const fn parameter(&self) -> &LocalParameter<F> {
        &self.param
    }

    /// Inclusive starting exponent `start` of the jet window.
    #[must_use]
    pub const fn start(&self) -> i64 {
        self.start
    }

    /// Smallest exclusive cutoff `N` (`O(t_P^N)`) at which the jet map is
    /// injective on `L(G)`.
    #[must_use]
    pub const fn injective_cutoff(&self) -> i64 {
        self.injective_cutoff
    }

    /// Number of coefficients `injective_cutoff() - start()` needed for exact
    /// injectivity.
    #[must_use]
    pub fn injective_precision(&self) -> usize {
        usize::try_from(self.injective_cutoff - self.start).unwrap_or(0)
    }

    /// Compute the truncated Laurent jet coefficients over `[start, injective_cutoff)`
    /// for `coords` directly into `out` with zero heap allocations.
    ///
    /// # Panics
    ///
    /// Panics if `coords` belongs to a different space or
    /// `out.len() != self.injective_precision()` (`E3`).
    #[track_caller]
    pub fn jets_into(&self, coords: &Coordinates<F>, out: &mut [Elem<F>]) {
        assert_same_space(
            "LocalJetMap::jets_into",
            &self.space_token,
            coords.space_token(),
        );
        let span = self.injective_precision();
        assert_eq!(
            out.len(),
            span,
            "LocalJetMap::jets_into: output slice len ({}) != injective_precision ({span})",
            out.len()
        );
        out.fill(Elem::<F>::ZERO);
        for (bj, &c) in self.basis_jets.iter().zip(coords.as_slice().iter()) {
            if c.is_zero() {
                continue;
            }
            for (dst, &v) in out.iter_mut().zip(bj.iter()) {
                if !v.is_zero() {
                    *dst = dst.add(c.mul(v));
                }
            }
        }
    }

    /// Recover the unique [`Coordinates`] in `L(G)` matching `jet` across
    /// `[start, injective_cutoff)`, returning `Ok(None)` if `jet` does not
    /// lie in the image of `L(G)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `jet.cutoff() < self.injective_cutoff()`.
    ///
    /// # Panics
    ///
    /// Panics if `jet` uses a different [`LocalParameter`] (`E3`).
    #[track_caller]
    pub fn from_jet(&self, jet: &LaurentJet<F>) -> Result<Option<Coordinates<F>>, Error> {
        assert!(
            self.param == *jet.parameter(),
            "LocalJetMap::from_jet: jet uses a different local parameter"
        );
        if jet.cutoff() < self.injective_cutoff {
            return Err(Error::InvalidCurveParameters {
                reason: "Laurent jet precision is below injective_cutoff",
            });
        }
        // Any nonzero coefficient strictly below `self.start` rules out membership in L(G).
        if let Some(v) = jet.valuation()
            && v < self.start
        {
            return Ok(None);
        }
        if self.dimension == 0 {
            return if jet.is_zero_to_cutoff() {
                Ok(Some(Coordinates::new(self.space_token.clone(), Vec::new())))
            } else {
                Ok(None)
            };
        }
        let span = self.injective_precision();
        let mut rhs = vec![Elem::<F>::ZERO; span];
        for (k, slot) in rhs.iter_mut().enumerate() {
            let exp = checked_add_i64(self.start, i64::try_from(k).unwrap_or(0), "from_jet exp")?;
            *slot = jet.coefficient(exp).unwrap_or(Elem::<F>::ZERO);
        }
        let Some(sol) = solve_linear(self.jet_matrix.clone(), &rhs)? else {
            return Ok(None);
        };
        Ok(Some(Coordinates::new(self.space_token.clone(), sol)))
    }
}
