//! Reduced univariate rational functions `a(x) / b(x)` over `Fq[x]`.

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::error::Error;

/// A canonical univariate rational function `num(x) / den(x) in Fq(x)`.
///
/// Representation guarantees:
/// - `den` is nonzero and monic;
/// - `gcd(num, den) == 1`;
/// - the zero rational function is uniquely `0 / 1`.
#[derive(Clone, Debug)]
pub struct RationalFunction<F: FieldBuffer> {
    num: Polynomial<F>,
    den: Polynomial<F>,
}

impl<F: FieldBuffer> PartialEq for RationalFunction<F> {
    fn eq(&self, other: &Self) -> bool {
        self.num == other.num && self.den == other.den
    }
}

impl<F: FieldBuffer> Eq for RationalFunction<F> {}

impl<F: FieldBuffer> RationalFunction<F> {
    /// The zero rational function `0 / 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if allocating the unit denominator
    /// fails.
    pub fn zero() -> Result<Self, Error> {
        Ok(Self {
            num: Polynomial::zero(),
            den: Polynomial::one()?,
        })
    }

    /// The constant rational function `1 / 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if allocation fails.
    pub fn one() -> Result<Self, Error> {
        Ok(Self {
            num: Polynomial::one()?,
            den: Polynomial::one()?,
        })
    }

    /// A constant rational function `c / 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if allocation fails.
    pub fn constant(c: Elem<F>) -> Result<Self, Error> {
        Ok(Self {
            num: Polynomial::constant(c)?,
            den: Polynomial::one()?,
        })
    }

    /// The coordinate rational function `x / 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if allocation fails.
    pub fn variable() -> Result<Self, Error> {
        Ok(Self {
            num: Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?,
            den: Polynomial::one()?,
        })
    }

    /// Wrap a polynomial `p(x)` as `p(x) / 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if allocation fails.
    pub fn from_polynomial(poly: Polynomial<F>) -> Result<Self, Error> {
        Ok(Self {
            num: poly,
            den: Polynomial::one()?,
        })
    }

    /// Construct and reduce `num(x) / den(x)` to lowest terms with monic
    /// denominator.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DivisionByZero`] when `den` is zero, or
    /// [`Error::ReserveFailed`] on allocation failure.
    pub fn new(num: Polynomial<F>, den: Polynomial<F>) -> Result<Self, Error> {
        if den.is_zero() {
            return Err(Error::DivisionByZero);
        }
        if num.is_zero() {
            return Self::zero();
        }
        let g = num.gcd(&den)?;
        let (mut n, mut d) = if g.degree().is_some_and(|deg| deg > 0) {
            let n = crate::geometry::divide_exact_checked(&num, &g, "rational reduction")?;
            let d = crate::geometry::divide_exact_checked(&den, &g, "rational reduction")?;
            (n, d)
        } else {
            (num, den)
        };
        if let Some(lc) = d.leading_coefficient()
            && !lc.is_one()
        {
            let inv = lc.inv();
            n.scale_assign(inv);
            d.scale_assign(inv);
        }
        Ok(Self { num: n, den: d })
    }

    /// Numerator polynomial in canonical reduced form.
    #[must_use]
    pub const fn numerator(&self) -> &Polynomial<F> {
        &self.num
    }

    /// Monic denominator polynomial in canonical reduced form.
    #[must_use]
    pub const fn denominator(&self) -> &Polynomial<F> {
        &self.den
    }

    /// Whether this rational function is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    /// Whether this rational function is one.
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.num.is_one() && self.den.is_one()
    }

    /// Whether the denominator is `1` (an element of `Fq[x]`).
    #[must_use]
    pub fn is_polynomial(&self) -> bool {
        self.den.is_one()
    }

    /// Return the constant value if this rational function lies in `Fq`.
    #[must_use]
    pub fn as_constant(&self) -> Option<Elem<F>> {
        if !self.den.is_one() {
            return None;
        }
        match self.num.degree() {
            None => Some(Elem::<F>::ZERO),
            Some(0) => Some(self.num.coefficient(0)),
            Some(_) => None,
        }
    }

    /// Return `self + rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn add(&self, rhs: &Self) -> Result<Self, Error> {
        if self.is_zero() {
            return Ok(rhs.clone());
        }
        if rhs.is_zero() {
            return Ok(self.clone());
        }
        if self.den == rhs.den {
            return Self::new(self.num.add(&rhs.num)?, self.den.clone());
        }
        let lhs_term = self.num.multiply(&rhs.den)?;
        let rhs_term = rhs.num.multiply(&self.den)?;
        let num = lhs_term.add(&rhs_term)?;
        let den = self.den.multiply(&rhs.den)?;
        Self::new(num, den)
    }

    /// Return `self - rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn sub(&self, rhs: &Self) -> Result<Self, Error> {
        if rhs.is_zero() {
            return Ok(self.clone());
        }
        let neg_rhs = rhs.neg();
        self.add(&neg_rhs)
    }

    /// Return `-self`.
    #[must_use]
    pub fn neg(&self) -> Self {
        let mut num = self.num.clone();
        num.negate_assign();
        Self {
            num,
            den: self.den.clone(),
        }
    }

    /// Return `c * self`.
    #[must_use]
    pub fn scale(&self, c: Elem<F>) -> Self {
        if c.is_zero() || self.is_zero() {
            return Self {
                num: Polynomial::zero(),
                den: Polynomial::one().unwrap_or_else(|_| self.den.clone()),
            };
        }
        let mut num = self.num.clone();
        num.scale_assign(c);
        Self {
            num,
            den: self.den.clone(),
        }
    }

    /// Return `self * rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn mul(&self, rhs: &Self) -> Result<Self, Error> {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        let num = self.num.multiply(&rhs.num)?;
        let den = self.den.multiply(&rhs.den)?;
        Self::new(num, den)
    }

    /// Return `1 / self`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DivisionByZero`] when `self` is zero.
    pub fn inv(&self) -> Result<Self, Error> {
        if self.is_zero() {
            return Err(Error::DivisionByZero);
        }
        Self::new(self.den.clone(), self.num.clone())
    }

    /// Return `self / rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DivisionByZero`] when `rhs` is zero.
    pub fn div(&self, rhs: &Self) -> Result<Self, Error> {
        let inv = rhs.inv()?;
        self.mul(&inv)
    }

    /// Raise `self` to a signed integer exponent `exp`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DivisionByZero`] when `self` is zero and `exp < 0`.
    pub fn pow(&self, exp: i64) -> Result<Self, Error> {
        if exp == 0 {
            return Self::one();
        }
        let (base, mut e) = if exp < 0 {
            (self.inv()?, exp.unsigned_abs())
        } else {
            (self.clone(), exp.unsigned_abs())
        };
        let mut acc = Self::one()?;
        let mut cur = base;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(&cur)?;
            }
            e >>= 1;
            if e > 0 {
                cur = cur.mul(&cur)?;
            }
        }
        Ok(acc)
    }

    /// Formal derivative `(n' d - n d') / d^2` in characteristic `p`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn formal_derivative(&self) -> Result<Self, Error> {
        if self.is_zero() {
            return Self::zero();
        }
        let dn = self.num.formal_derivative()?;
        let dd = self.den.formal_derivative()?;
        let t1 = dn.multiply(&self.den)?;
        let t2 = self.num.multiply(&dd)?;
        let num = t1.sub(&t2)?;
        let den = self.den.multiply(&self.den)?;
        Self::new(num, den)
    }

    /// Valuation at infinity: `deg(den) - deg(num)` (or `None` for zero).
    #[must_use]
    pub fn infinity_valuation(&self) -> Option<i64> {
        let dn = self.num.degree()?;
        let dd = self.den.degree().unwrap_or(0);
        Some(i64::try_from(dd).ok()? - i64::try_from(dn).ok()?)
    }

    /// Valuation at a monic irreducible polynomial `prime` (or `None` for zero).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn prime_valuation(&self, prime: &Polynomial<F>) -> Result<Option<i64>, Error> {
        if self.is_zero() {
            return Ok(None);
        }
        let vn = poly_prime_valuation(&self.num, prime)?;
        let vd = poly_prime_valuation(&self.den, prime)?;
        Ok(Some(vn - vd))
    }

    /// Evaluate at `alpha in Fq`, returning `None` if `alpha` is a pole.
    #[must_use]
    pub fn evaluate(&self, alpha: Elem<F>) -> Option<Elem<F>> {
        let d = self.den.evaluate(alpha);
        if d.is_zero() {
            return None;
        }
        let n = self.num.evaluate(alpha);
        Some(n.mul(d.inv()))
    }
}

/// Exact `p`-adic valuation of a nonzero univariate polynomial `a` at monic
/// irreducible `prime`.
pub(crate) fn poly_prime_valuation<F: FieldBuffer>(
    a: &Polynomial<F>,
    prime: &Polynomial<F>,
) -> Result<i64, Error> {
    debug_assert!(!a.is_zero());
    debug_assert!(prime.degree().is_some_and(|d| d >= 1));
    let mut cur = a.clone();
    let mut v = 0_i64;
    let mut q = Polynomial::zero();
    let mut r = Polynomial::zero();
    loop {
        cur.div_rem_into(prime, &mut q, &mut r)
            .map_err(|_| Error::GeometryOverflow {
                resource: "prime valuation division",
            })?;
        if !r.is_zero() {
            break;
        }
        v = v.checked_add(1).ok_or(Error::GeometryOverflow {
            resource: "prime valuation",
        })?;
        core::mem::swap(&mut cur, &mut q);
    }
    Ok(v)
}
