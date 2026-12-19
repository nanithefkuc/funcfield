//! Non-flattening sparse mixed-radix element values for recursive towers
//! `K_0 = Fq(x_0) < K_1 < ... < K_m`.

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};

use crate::error::Error;
use crate::function::rational::RationalFunction;
use crate::geometry::{checked_mul, try_reserve_vec};

/// Native non-flattening element value of a [`crate::field::RecursiveTower`].
///
/// Stored sparsely as canonically sorted `(exponents, coeff)` terms over
/// `Fq(x_0)`, where `exponents = [e_1, ..., e_m]` satisfies `0 <= e_i < n_i`
/// for the tower's relative step degrees `n_1, ..., n_m`, representing
/// `sum coeff(x_0) * x_1^{e_1} * ... * x_m^{e_m}`.
#[derive(Clone, Debug)]
pub struct TowerElement<F: FieldBuffer> {
    height: usize,
    terms: Vec<(Vec<usize>, RationalFunction<F>)>,
}

impl<F: FieldBuffer> PartialEq for TowerElement<F> {
    fn eq(&self, other: &Self) -> bool {
        self.height == other.height && self.terms == other.terms
    }
}

impl<F: FieldBuffer> Eq for TowerElement<F> {}

impl<F: FieldBuffer> TowerElement<F> {
    /// Zero element at tower `height`.
    #[must_use]
    pub const fn zero(height: usize) -> Self {
        Self {
            height,
            terms: Vec::new(),
        }
    }

    /// Constant `1` at tower `height`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn one(height: usize) -> Result<Self, Error> {
        Self::from_rational(height, RationalFunction::one()?)
    }

    /// Embed a constant scalar `c in Fq` at tower `height`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn constant(height: usize, c: Elem<F>) -> Result<Self, Error> {
        Self::from_rational(height, RationalFunction::constant(c)?)
    }

    /// Embed a base rational function `r(x_0) in Fq(x_0)` at tower `height`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn from_rational(height: usize, r: RationalFunction<F>) -> Result<Self, Error> {
        if r.is_zero() {
            return Ok(Self::zero(height));
        }
        Ok(Self {
            height,
            terms: vec![(vec![0_usize; height], r)],
        })
    }

    /// Generator `x_level` (`0 <= level <= height`) at tower `height`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `level > height` (`E3`).
    #[track_caller]
    pub fn generator(height: usize, level: usize) -> Result<Self, Error> {
        assert!(
            level <= height,
            "TowerElement::generator: level {level} exceeds tower height {height}"
        );
        if level == 0 {
            return Self::from_rational(height, RationalFunction::variable()?);
        }
        let mut exp = vec![0_usize; height];
        exp[level - 1] = 1;
        Ok(Self {
            height,
            terms: vec![(exp, RationalFunction::one()?)],
        })
    }

    /// Construct from raw `(exponents, coeff)` pairs, merging duplicates and
    /// dropping zero coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolynomial`] if any exponent tuple has length
    /// different from `height`.
    pub fn from_terms(
        height: usize,
        raw: impl IntoIterator<Item = (Vec<usize>, RationalFunction<F>)>,
    ) -> Result<Self, Error> {
        let mut terms: Vec<(Vec<usize>, RationalFunction<F>)> = Vec::new();
        for (exp, coeff) in raw {
            if exp.len() != height {
                return Err(Error::InvalidPolynomial {
                    reason: "tower element exponent length does not match tower height",
                });
            }
            if !coeff.is_zero() {
                terms.push((exp, coeff));
            }
        }
        terms.sort_by(|(a, _), (b, _)| a.cmp(b));
        let mut merged: Vec<(Vec<usize>, RationalFunction<F>)> = Vec::new();
        for (exp, coeff) in terms {
            if let Some((last_exp, last_c)) = merged.last_mut()
                && *last_exp == exp
            {
                let sum = last_c.add(&coeff)?;
                if sum.is_zero() {
                    merged.pop();
                } else {
                    *last_c = sum;
                }
            } else {
                merged.push((exp, coeff));
            }
        }
        Ok(Self {
            height,
            terms: merged,
        })
    }

    /// Tower height `m` (number of relative steps above `Fq(x_0)`).
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Whether this element is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Whether this element equals `1`.
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.terms.len() == 1 && self.terms[0].0.iter().all(|&e| e == 0) && self.terms[0].1.is_one()
    }

    /// Sparse canonically sorted `(exponents, coeff)` terms.
    #[must_use]
    pub fn terms(&self) -> &[(Vec<usize>, RationalFunction<F>)] {
        &self.terms
    }

    /// Return `Some(r(x_0))` if this element lies in `Fq(x_0)`.
    #[must_use]
    pub fn as_rational(&self) -> Option<&RationalFunction<F>> {
        if self.terms.is_empty() {
            return None;
        }
        if self.terms.len() == 1 && self.terms[0].0.iter().all(|&e| e == 0) {
            Some(&self.terms[0].1)
        } else {
            None
        }
    }

    /// Return `Some(c)` if this element is a constant in `Fq`.
    #[must_use]
    pub fn as_constant(&self) -> Option<Elem<F>> {
        if self.terms.is_empty() {
            return Some(Elem::<F>::ZERO);
        }
        self.as_rational()?.as_constant()
    }

    /// Embed this element from height `m` into a taller tower of height
    /// `new_height >= m` by zero-padding higher exponents.
    pub(crate) fn lift_to_height(&self, new_height: usize) -> Result<Self, Error> {
        debug_assert!(new_height >= self.height);
        if new_height == self.height {
            return Ok(self.clone());
        }
        let mut terms = try_reserve_vec(self.terms.len(), "lifted tower terms")?;
        for (exp, c) in &self.terms {
            let mut next = Vec::with_capacity(new_height);
            next.extend_from_slice(exp);
            next.resize(new_height, 0);
            terms.push((next, c.clone()));
        }
        Ok(Self {
            height: new_height,
            terms,
        })
    }

    /// Split a height-`m` (`m >= 1`) element into univariate polynomial
    /// coefficients in `x_m` over `K_{m-1}`: returns length-`n_m` vector of
    /// height-`(m - 1)` elements.
    pub(crate) fn split_top_variable(&self, top_degree: usize) -> Result<Vec<Self>, Error> {
        debug_assert!(self.height >= 1);
        let lower_h = self.height - 1;
        let mut buckets: Vec<Vec<(Vec<usize>, RationalFunction<F>)>> = vec![Vec::new(); top_degree];
        for (exp, c) in &self.terms {
            let top_e = exp[lower_h];
            debug_assert!(top_e < top_degree);
            buckets[top_e].push((exp[..lower_h].to_vec(), c.clone()));
        }
        let mut out = try_reserve_vec(top_degree, "split tower coeffs")?;
        for b in buckets {
            out.push(Self::from_terms(lower_h, b)?);
        }
        Ok(out)
    }

    /// Combine univariate coefficients in `x_m` over `K_{m-1}` back into a
    /// height-`m` element.
    pub(crate) fn combine_top_variable(coeffs: &[Self]) -> Result<Self, Error> {
        let lower_h = coeffs.first().map_or(0, |c| c.height);
        let new_h = lower_h + 1;
        let mut raw = Vec::new();
        for (top_e, elem) in coeffs.iter().enumerate() {
            debug_assert_eq!(elem.height, lower_h);
            for (exp, rf) in &elem.terms {
                let mut full = Vec::with_capacity(new_h);
                full.extend_from_slice(exp);
                full.push(top_e);
                raw.push((full, rf.clone()));
            }
        }
        Self::from_terms(new_h, raw)
    }

    /// Add two tower elements of the same height.
    pub(crate) fn add_raw(&self, rhs: &Self) -> Result<Self, Error> {
        debug_assert_eq!(self.height, rhs.height);
        let mut raw = Vec::with_capacity(self.terms.len() + rhs.terms.len());
        raw.extend(self.terms.iter().cloned());
        raw.extend(rhs.terms.iter().cloned());
        Self::from_terms(self.height, raw)
    }

    /// Negate this tower element.
    #[must_use]
    pub(crate) fn neg_raw(&self) -> Self {
        let terms = self
            .terms
            .iter()
            .map(|(e, c)| (e.clone(), c.neg()))
            .collect();
        Self {
            height: self.height,
            terms,
        }
    }

    /// Scale this tower element by `scalar in Fq`.
    #[must_use]
    pub(crate) fn scale_raw(&self, scalar: Elem<F>) -> Self {
        if scalar.is_zero() {
            return Self::zero(self.height);
        }
        let terms = self
            .terms
            .iter()
            .map(|(e, c)| (e.clone(), c.scale(scalar)))
            .collect();
        Self {
            height: self.height,
            terms,
        }
    }

    /// Convert to a dense mixed-radix ambient vector of length `prod step_degrees`
    /// (for `X7` ambient flag RREF canonicalization), ordered lexicographically
    /// by `(e_1, ..., e_m)`.
    pub(crate) fn to_ambient_vec(
        &self,
        step_degrees: &[usize],
    ) -> Result<Vec<RationalFunction<F>>, Error> {
        debug_assert_eq!(step_degrees.len(), self.height);
        let mut total = 1_usize;
        for &d in step_degrees {
            total = checked_mul(total, d, "tower ambient product dimension")?;
        }
        let mut out = try_reserve_vec(total, "tower ambient vector")?;
        for _ in 0..total {
            out.push(RationalFunction::zero()?);
        }
        for (exp, rf) in &self.terms {
            let mut idx = 0_usize;
            for (&e, &d) in exp.iter().zip(step_degrees.iter()) {
                idx = idx * d + e;
            }
            out[idx] = rf.clone();
        }
        Ok(out)
    }

    /// Reconstruct a sparse `TowerElement` from a dense mixed-radix ambient
    /// vector (inverse of `to_ambient_vec`).
    pub(crate) fn from_ambient_vec(
        step_degrees: &[usize],
        ambient: &[RationalFunction<F>],
    ) -> Result<Self, Error> {
        let height = step_degrees.len();
        let mut raw = Vec::new();
        for (mut idx, rf) in ambient.iter().enumerate() {
            if rf.is_zero() {
                continue;
            }
            let mut exp = vec![0_usize; height];
            for pos in (0..height).rev() {
                let d = step_degrees[pos];
                exp[pos] = idx % d;
                idx /= d;
            }
            raw.push((exp, rf.clone()));
        }
        Self::from_terms(height, raw)
    }
}
