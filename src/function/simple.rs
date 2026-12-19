//! Simple-extension element values `sum_{j=0}^{n-1} r_j(x) y^j` in user
//! presentation coordinates (never internal rescaled `Y = c_n y`).

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer};
use poly_ring::poly::Polynomial;

use crate::error::Error;
use crate::function::rational::RationalFunction;
use crate::geometry::try_reserve_vec;
use crate::hess::poly_lcm;
use crate::order::reduce_poly_vec_fraction;

/// Value representation of an element `sum_{j=0}^{n-1} r_j(x) * y^j` of a
/// [`crate::field::SimpleExtension`] in the caller's original presentation
/// coordinates `1, y, ..., y^{n-1}`.
#[derive(Clone, Debug)]
pub struct SimpleElement<F: FieldBuffer> {
    coeffs: Vec<RationalFunction<F>>,
}

impl<F: FieldBuffer> PartialEq for SimpleElement<F> {
    fn eq(&self, other: &Self) -> bool {
        self.coeffs == other.coeffs
    }
}

impl<F: FieldBuffer> Eq for SimpleElement<F> {}

impl<F: FieldBuffer> SimpleElement<F> {
    /// Construct from a slice of `n` rational coordinate functions
    /// `[r_0(x), ..., r_{n-1}(x)]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolynomial`] if `coeffs` is empty.
    pub fn from_coefficients(coeffs: Vec<RationalFunction<F>>) -> Result<Self, Error> {
        if coeffs.is_empty() {
            return Err(Error::InvalidPolynomial {
                reason: "simple element must have positive coordinate length",
            });
        }
        Ok(Self { coeffs })
    }

    /// Number of presentation coordinates `n = [K : Fq(x)]`.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.coeffs.len()
    }

    /// Borrow all `n` coordinate rational functions `[r_0(x), ..., r_{n-1}(x)]`.
    #[must_use]
    pub fn coefficients(&self) -> &[RationalFunction<F>] {
        &self.coeffs
    }

    /// Borrow coordinate `j` (`r_j(x)` for `y^j`).
    ///
    /// # Panics
    ///
    /// Panics if `j >= self.degree()` (`E3`).
    #[must_use]
    #[track_caller]
    pub fn coefficient(&self, j: usize) -> &RationalFunction<F> {
        assert!(
            j < self.coeffs.len(),
            "SimpleElement::coefficient: index {j} out of bounds for degree {}",
            self.coeffs.len()
        );
        &self.coeffs[j]
    }

    /// Whether every coordinate is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.coeffs.iter().all(RationalFunction::is_zero)
    }

    /// Whether this element equals `1`.
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.coeffs[0].is_one() && self.coeffs[1..].iter().all(RationalFunction::is_zero)
    }

    /// Return `Some(r_0)` if this element lies in the base rational subfield
    /// `Fq(x)` (`r_j == 0` for all `j >= 1`).
    #[must_use]
    pub fn as_rational(&self) -> Option<&RationalFunction<F>> {
        if self.coeffs[1..].iter().all(RationalFunction::is_zero) {
            Some(&self.coeffs[0])
        } else {
            None
        }
    }

    /// Return `Some(c)` if this element is a constant in `Fq`.
    #[must_use]
    pub fn as_constant(&self) -> Option<Elem<F>> {
        self.as_rational()?.as_constant()
    }

    /// Convert from internal monic `Y`-coordinates `(y_num, y_den)` where
    /// `Y = c_n(x) * y` to user `y`-coordinates (`r_j = (y_num[j] * c_n^j) / y_den`).
    pub(crate) fn from_internal_y(
        y_num: &[Polynomial<F>],
        y_den: &Polynomial<F>,
        leading_y_coeff: &Polynomial<F>,
    ) -> Result<Self, Error> {
        let n = y_num.len();
        let mut coeffs = try_reserve_vec(n, "simple element user coords")?;
        let mut cn_pow = Polynomial::one()?;
        for (j, num_j) in y_num.iter().enumerate() {
            if num_j.is_zero() {
                coeffs.push(RationalFunction::zero()?);
            } else {
                let scaled = if cn_pow.is_one() {
                    num_j.clone()
                } else {
                    num_j.multiply(&cn_pow)?
                };
                coeffs.push(RationalFunction::new(scaled, y_den.clone())?);
            }
            if j + 1 < n && !leading_y_coeff.is_one() {
                cn_pow = cn_pow.multiply(leading_y_coeff)?;
            }
        }
        Ok(Self { coeffs })
    }

    /// Convert from user `y`-coordinates to internal monic `Y`-coordinates
    /// `(y_num, y_den)` where `Y = c_n(x) * y` (`q_j = r_j / c_n^j`).
    pub(crate) fn to_internal_y(
        &self,
        leading_y_coeff: &Polynomial<F>,
    ) -> Result<(Vec<Polynomial<F>>, Polynomial<F>), Error> {
        let n = self.coeffs.len();
        // Put each r_j / c_n^j over a common denominator.
        let mut scaled_rfs = try_reserve_vec(n, "internal Y rationals")?;
        let mut cn_pow = Polynomial::one()?;
        let mut common_den = Polynomial::one()?;
        for (j, rj) in self.coeffs.iter().enumerate() {
            let qj = if rj.is_zero() {
                RationalFunction::zero()?
            } else if cn_pow.is_one() {
                rj.clone()
            } else {
                RationalFunction::new(rj.numerator().clone(), rj.denominator().multiply(&cn_pow)?)?
            };
            common_den = poly_lcm(&common_den, qj.denominator())?;
            scaled_rfs.push(qj);
            if j + 1 < n && !leading_y_coeff.is_one() {
                cn_pow = cn_pow.multiply(leading_y_coeff)?;
            }
        }
        let mut y_num = try_reserve_vec(n, "internal Y numerators")?;
        for qj in &scaled_rfs {
            if qj.is_zero() {
                y_num.push(Polynomial::zero());
            } else {
                let mult = crate::geometry::divide_exact_checked(
                    &common_den,
                    qj.denominator(),
                    "internal Y common denominator",
                )?;
                y_num.push(qj.numerator().multiply(&mult)?);
            }
        }
        reduce_poly_vec_fraction(y_num, common_den)
    }
}
