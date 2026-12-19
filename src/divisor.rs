//! Formal divisors `D = sum n_P * P` with checked `Z`-module arithmetic,
//! canonical `PlaceKey`-sorted sparse representation, and field provenance.

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use fgf::FieldBuffer;

use crate::error::Error;
use crate::geometry::{checked_add_i64, checked_mul_i64, try_reserve_vec};
use crate::identity::{FieldToken, assert_same_field};
use crate::place::Place;

/// A formal divisor `D = sum n_P * P` supported on finitely many places of a
/// function field `K/Fq`.
///
/// Terms are stored canonically sorted by [`crate::place::PlaceKey`] with all
/// zero-coefficient entries omitted. Operations combining divisors or places
/// from unrelated function fields panic before mutation (`E3`).
#[derive(Clone)]
pub struct Divisor<F: FieldBuffer> {
    field_token: FieldToken,
    terms: Vec<(Place<F>, i64)>,
}

impl<F: FieldBuffer> fmt::Debug for Divisor<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Divisor")
            .field("support_len", &self.terms.len())
            .field("terms", &self.terms)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> PartialEq for Divisor<F> {
    fn eq(&self, other: &Self) -> bool {
        self.field_token.same(&other.field_token) && self.terms == other.terms
    }
}

impl<F: FieldBuffer> Eq for Divisor<F> {}

impl<F: FieldBuffer> Divisor<F> {
    pub(crate) fn zero_with_token(field_token: FieldToken) -> Self {
        Self {
            field_token,
            terms: Vec::new(),
        }
    }

    pub(crate) fn from_terms_with_token(
        field_token: FieldToken,
        raw_terms: impl IntoIterator<Item = (Place<F>, i64)>,
    ) -> Result<Self, Error> {
        let mut collected: Vec<(Place<F>, i64)> = Vec::new();
        for (place, coeff) in raw_terms {
            assert_same_field("Divisor::from_terms", &field_token, place.field_token());
            if coeff != 0 {
                collected.push((place, coeff));
            }
        }
        collected.sort_by(|(a, _), (b, _)| a.key().cmp(b.key()));

        let mut merged: Vec<(Place<F>, i64)> = Vec::new();
        for (place, coeff) in collected {
            if let Some((last_place, last_coeff)) = merged.last_mut()
                && last_place.key() == place.key()
            {
                *last_coeff = checked_add_i64(*last_coeff, coeff, "divisor term merge")?;
                if *last_coeff == 0 {
                    merged.pop();
                }
            } else {
                merged.push((place, coeff));
            }
        }
        Ok(Self {
            field_token,
            terms: merged,
        })
    }

    pub(crate) fn field_token(&self) -> &FieldToken {
        &self.field_token
    }

    /// Construct the zero divisor on `field`.
    #[must_use]
    pub fn zero(field: &crate::field::FunctionField<F>) -> Self {
        Self::zero_with_token(field.field_token().clone())
    }

    /// Construct a single-place divisor `coeff * place`.
    #[must_use]
    pub fn from_place(place: Place<F>, coeff: i64) -> Self {
        let field_token = place.field_token().clone();
        if coeff == 0 {
            return Self::zero_with_token(field_token);
        }
        Self {
            field_token,
            terms: alloc::vec![(place, coeff)],
        }
    }

    /// Construct a divisor on `field` from `(place, coeff)` pairs, merging
    /// duplicate places with checked `i64` arithmetic and dropping zeros.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if duplicate coefficients overflow `i64`.
    ///
    /// # Panics
    ///
    /// Panics if any place belongs to a different function field (`E3`).
    #[track_caller]
    pub fn from_terms(
        field: &crate::field::FunctionField<F>,
        terms: impl IntoIterator<Item = (Place<F>, i64)>,
    ) -> Result<Self, Error> {
        Self::from_terms_with_token(field.field_token().clone(), terms)
    }

    /// Whether this divisor is the zero divisor (empty support).
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Whether every coefficient is nonnegative (`D >= 0`).
    #[must_use]
    pub fn is_effective(&self) -> bool {
        self.terms.iter().all(|(_, c)| *c >= 0)
    }

    /// Number of places in the support of this divisor.
    #[must_use]
    pub fn support_len(&self) -> usize {
        self.terms.len()
    }

    /// Canonical `PlaceKey`-sorted slice of nonzero `(place, coeff)` terms.
    #[must_use]
    pub fn terms(&self) -> &[(Place<F>, i64)] {
        &self.terms
    }

    /// Iterator over places in the support in canonical `PlaceKey` order.
    pub fn support(&self) -> impl Iterator<Item = &Place<F>> {
        self.terms.iter().map(|(p, _)| p)
    }

    /// Whether `self` and `other` belong to the same function field.
    #[must_use]
    pub fn same_field(&self, other: &Self) -> bool {
        self.field_token.same(&other.field_token)
    }

    /// Whether `place` belongs to this divisor's function field.
    #[must_use]
    pub fn owns_place(&self, place: &Place<F>) -> bool {
        self.field_token.same(place.field_token())
    }

    /// Coefficient `v_P(D)` of `place` in this divisor (`0` if outside support).
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different function field (`E3`).
    #[must_use]
    #[track_caller]
    pub fn coefficient(&self, place: &Place<F>) -> i64 {
        assert_same_field(
            "Divisor::coefficient",
            &self.field_token,
            place.field_token(),
        );
        self.terms
            .binary_search_by(|(p, _)| p.key().cmp(place.key()))
            .map_or(0, |idx| self.terms[idx].1)
    }

    /// Checked total degree `deg(D) = sum n_P * deg(P)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if the weighted sum overflows `i64`.
    pub fn degree(&self) -> Result<i64, Error> {
        let mut total = 0_i64;
        for (place, coeff) in &self.terms {
            let deg =
                crate::geometry::to_i64_checked(place.degree(), "place degree in divisor degree")?;
            let term = checked_mul_i64(*coeff, deg, "divisor degree term")?;
            total = checked_add_i64(total, term, "divisor degree sum")?;
        }
        Ok(total)
    }

    /// Sum `self + rhs` with checked `i64` arithmetic.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] on `i64` overflow or
    /// [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different function fields (`E3`).
    #[track_caller]
    pub fn add(&self, rhs: &Self) -> Result<Self, Error> {
        assert_same_field("Divisor::add", &self.field_token, &rhs.field_token);
        merge_divisors(self, rhs, |a, b| checked_add_i64(a, b, "divisor addition"))
    }

    /// Difference `self - rhs` with checked `i64` arithmetic.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] on `i64` overflow or
    /// [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different function fields (`E3`).
    #[track_caller]
    pub fn sub(&self, rhs: &Self) -> Result<Self, Error> {
        assert_same_field("Divisor::sub", &self.field_token, &rhs.field_token);
        merge_divisors(self, rhs, |a, b| {
            a.checked_sub(b).ok_or(Error::GeometryOverflow {
                resource: "divisor subtraction",
            })
        })
    }

    /// Negation `-self` with checked `i64` arithmetic.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if any coefficient equals `i64::MIN`.
    pub fn neg(&self) -> Result<Self, Error> {
        self.scale(-1)
    }

    /// Scalar multiple `k * self` with checked `i64` arithmetic.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] on `i64` overflow or
    /// [`Error::ReserveFailed`] on allocation failure.
    pub fn scale(&self, k: i64) -> Result<Self, Error> {
        if k == 0 || self.terms.is_empty() {
            return Ok(Self::zero_with_token(self.field_token.clone()));
        }
        let mut out = try_reserve_vec(self.terms.len(), "scaled divisor")?;
        for (p, c) in &self.terms {
            let nc = checked_mul_i64(*c, k, "divisor scaling")?;
            out.push((p.clone(), nc));
        }
        Ok(Self {
            field_token: self.field_token.clone(),
            terms: out,
        })
    }

    /// Effective positive part `D_+ = sum_{n_P > 0} n_P * P`.
    #[must_use]
    pub fn positive_part(&self) -> Self {
        let terms = self.terms.iter().filter(|(_, c)| *c > 0).cloned().collect();
        Self {
            field_token: self.field_token.clone(),
            terms,
        }
    }

    /// Effective negative part `D_- = sum_{n_P < 0} (-n_P) * P`, so
    /// `D = D_+ - D_-` with both parts effective.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if any coefficient equals `i64::MIN`.
    pub fn negative_part(&self) -> Result<Self, Error> {
        let mut terms = Vec::new();
        for (p, c) in &self.terms {
            if *c < 0 {
                let pos = c.checked_neg().ok_or(Error::GeometryOverflow {
                    resource: "divisor negative part",
                })?;
                terms.push((p.clone(), pos));
            }
        }
        Ok(Self {
            field_token: self.field_token.clone(),
            terms,
        })
    }

    /// Pointwise minimum `min(self, rhs)`.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different function fields (`E3`).
    #[must_use]
    #[track_caller]
    pub fn min(&self, rhs: &Self) -> Self {
        assert_same_field("Divisor::min", &self.field_token, &rhs.field_token);
        merge_divisors(self, rhs, |a, b| Ok(a.min(b))).expect("min never overflows")
    }

    /// Pointwise maximum `max(self, rhs)`.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different function fields (`E3`).
    #[must_use]
    #[track_caller]
    pub fn max(&self, rhs: &Self) -> Self {
        assert_same_field("Divisor::max", &self.field_token, &rhs.field_token);
        merge_divisors(self, rhs, |a, b| Ok(a.max(b))).expect("max never overflows")
    }

    /// Return the canonical anchor place `P^*` used for presentation-ambient
    /// Riemann–Roch flag normalization (`X7`):
    /// - max `PlaceKey` among places with strictly positive coefficient, or
    /// - `fallback` (first infinite place) if no positive term exists.
    pub(crate) fn canonical_anchor(&self, fallback: &Place<F>) -> Place<F> {
        for (p, c) in self.terms.iter().rev() {
            if *c > 0 {
                return p.clone();
            }
        }
        fallback.clone()
    }
}

fn merge_divisors<F: FieldBuffer>(
    lhs: &Divisor<F>,
    rhs: &Divisor<F>,
    combine: impl Fn(i64, i64) -> Result<i64, Error>,
) -> Result<Divisor<F>, Error> {
    let mut out = try_reserve_vec(lhs.terms.len() + rhs.terms.len(), "merged divisor")?;
    let (mut i, mut j) = (0_usize, 0_usize);
    while i < lhs.terms.len() && j < rhs.terms.len() {
        match lhs.terms[i].0.key().cmp(rhs.terms[j].0.key()) {
            Ordering::Less => {
                let c = combine(lhs.terms[i].1, 0)?;
                if c != 0 {
                    out.push((lhs.terms[i].0.clone(), c));
                }
                i += 1;
            }
            Ordering::Greater => {
                let c = combine(0, rhs.terms[j].1)?;
                if c != 0 {
                    out.push((rhs.terms[j].0.clone(), c));
                }
                j += 1;
            }
            Ordering::Equal => {
                let c = combine(lhs.terms[i].1, rhs.terms[j].1)?;
                if c != 0 {
                    out.push((lhs.terms[i].0.clone(), c));
                }
                i += 1;
                j += 1;
            }
        }
    }
    while i < lhs.terms.len() {
        let c = combine(lhs.terms[i].1, 0)?;
        if c != 0 {
            out.push((lhs.terms[i].0.clone(), c));
        }
        i += 1;
    }
    while j < rhs.terms.len() {
        let c = combine(0, rhs.terms[j].1)?;
        if c != 0 {
            out.push((rhs.terms[j].0.clone(), c));
        }
        j += 1;
    }
    Ok(Divisor {
        field_token: lhs.field_token.clone(),
        terms: out,
    })
}
