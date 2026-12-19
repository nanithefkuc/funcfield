//! Simple separable algebraic extension `SimpleExtension<F> = Fq(x)[y] / (f(x, y))`.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer};
use poly_ring::poly::{BivariatePolynomial, Polynomial};

use crate::error::Error;
use crate::field::unified::{
    FieldInner, FieldRep, FunctionField, SimpleFieldData, build_simple_fibre_places,
};
use crate::function::rational::RationalFunction;
use crate::function::simple::SimpleElement;
use crate::function::{Function, FunctionVal};
use crate::hess::certify_constants_and_genus;
use crate::identity::FieldToken;
use crate::order::{MonicEquation, Order};
use crate::params::Limits;

/// A certified separable simple algebraic extension `K = Fq(x)[y] / (f(x, y))`
/// with exact full constant field `Fq`.
///
/// Construction eagerly certifies separability (`df/dy != 0` and nonzero
/// Newton-power-sum trace discriminant), computes finite and infinite maximal
/// orders (`O_K`, `O_{K, inf}`) via monic smoothness certification or
/// wild-exact Pohst–Zassenhaus Round-2, and proves irreducibility, full
/// constants (`dim L_A(0) == 1`), and exact genus `g = 1 - n + sum r_i`.
#[derive(Clone)]
pub struct SimpleExtension<F: FieldBuffer> {
    inner: Arc<FieldInner<F>>,
}

impl<F: FieldBuffer> fmt::Debug for SimpleExtension<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SimpleExtension")
            .field("base_field", &F::NAME)
            .field("degree", &self.degree())
            .field("genus", &self.genus())
            .finish()
    }
}

impl<F: FieldBuffer> PartialEq for SimpleExtension<F> {
    fn eq(&self, other: &Self) -> bool {
        self.inner.token.same(&other.inner.token)
    }
}

impl<F: FieldBuffer> Eq for SimpleExtension<F> {}

impl<F: FieldBuffer> SimpleExtension<F> {
    pub(crate) fn from_inner(inner: Arc<FieldInner<F>>) -> Self {
        Self { inner }
    }

    pub(crate) fn data(&self) -> &SimpleFieldData<F> {
        match &self.inner.rep {
            FieldRep::Simple(s) => s,
            _ => unreachable!("SimpleExtension always wraps FieldRep::Simple"),
        }
    }

    /// Certify and construct `Fq(x)[y] / (equation(x, y))` under `limits`.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidPolynomial`] if `equation` is zero, constant in `y`,
    ///   or has nonconstant `x`-content.
    /// - [`Error::Inseparable`] if `df/dy == 0`.
    /// - [`Error::Reducible`] if `equation` splits over `Fq(x)` or has repeated
    ///   factors.
    /// - [`Error::ConstantFieldExtension`] if `equation` is irreducible over
    ///   `Fq(x)` but its full constant field is a proper extension `Fq^d`.
    /// - [`Error::ResourceLimit`] if degree, genus, or workspace exceeds `limits`.
    pub fn new(equation: BivariatePolynomial<F>, limits: Limits) -> Result<Self, Error> {
        Self::new_with_options(equation, false, limits)
    }

    pub(crate) fn new_with_options(
        equation: BivariatePolynomial<F>,
        force_round2: bool,
        limits: Limits,
    ) -> Result<Self, Error> {
        // Stage 1: Validate & rescale to monic f_tilde(x, Y) = 0.
        let (monic_eq, leading_y_coeff, is_originally_monic) =
            MonicEquation::from_bivariate(&equation, limits)?;

        // Stage 2: Separable algebra check (df/dY != 0 and trace discriminant != 0).
        if !monic_eq.is_derivative_nonzero() {
            return Err(Error::Inseparable);
        }
        let discriminant = monic_eq.discriminant()?;
        if discriminant.is_zero() {
            return Err(Error::Reducible);
        }

        // Stage 3: Normalize finite and infinite maximal orders.
        let finite_order = Order::maximize_finite(
            monic_eq.clone(),
            &discriminant,
            is_originally_monic,
            force_round2,
            limits,
        )?;
        let (k_inf, inf_eq) = monic_eq.infinite_equation()?;
        let infinite_order = Order::maximize_infinite(inf_eq, limits)?;

        // Stage 4: Simultaneous irreducibility, exact full-constants, and genus certificate.
        let genus = certify_constants_and_genus(&finite_order, &infinite_order, k_inf, limits)?;

        // Stage 5: Split infinite prime u = 1/x and construct certified field handle.
        let u_poly = Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
        let inf_primes = infinite_order.split_prime(&u_poly)?;

        let data = SimpleFieldData {
            user_equation: equation,
            monic_eq,
            leading_y_coeff,
            k_inf,
            finite_order,
            infinite_order,
            discriminant,
        };
        let token = FieldToken::new();
        let infinite_places = build_simple_fibre_places(&token, &data, true, inf_primes, limits)?;
        let inner = Arc::new(FieldInner {
            token,
            genus,
            infinite_places,
            rep: FieldRep::Simple(Box::new(data)),
        });
        Ok(Self { inner })
    }

    /// Defining bivariate polynomial `f(x, y)` in user coordinates.
    #[must_use]
    pub fn equation(&self) -> &BivariatePolynomial<F> {
        &self.data().user_equation
    }

    /// Extension degree `n = [K : Fq(x)]`.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.data().monic_eq.degree
    }

    /// Exact genus `g(K)`.
    #[must_use]
    pub fn genus(&self) -> usize {
        self.inner.genus
    }

    /// Convert into a [`FunctionField`] sharing the exact same provenance.
    #[must_use]
    pub fn as_function_field(&self) -> FunctionField<F> {
        FunctionField::from_inner(Arc::clone(&self.inner))
    }

    /// The user presentation generator `y in K`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn y(&self) -> Result<Function<F>, Error> {
        let s = self.data();
        let n = s.monic_eq.degree;
        if n == 1 {
            // c_1(x) * y + c_0(x) = 0 => y = -a_0(x) / c_1(x).
            let rf =
                RationalFunction::new(s.monic_eq.coeffs[0].negated(), s.leading_y_coeff.clone())?;
            let elem = SimpleElement::from_coefficients(vec![rf])?;
            return Ok(Function::from_parts(
                Arc::clone(&self.inner),
                FunctionVal::Simple(elem),
            ));
        }
        let mut coeffs = Vec::with_capacity(n);
        coeffs.push(RationalFunction::zero()?);
        coeffs.push(RationalFunction::one()?);
        for _ in 2..n {
            coeffs.push(RationalFunction::zero()?);
        }
        let elem = SimpleElement::from_coefficients(coeffs)?;
        Ok(Function::from_parts(
            Arc::clone(&self.inner),
            FunctionVal::Simple(elem),
        ))
    }

    /// Construct a [`Function`] from a user-coordinate [`SimpleElement`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolynomial`] if `elem.degree() != self.degree()`.
    pub fn from_element(&self, elem: SimpleElement<F>) -> Result<Function<F>, Error> {
        if elem.degree() != self.degree() {
            return Err(Error::InvalidPolynomial {
                reason: "SimpleElement coordinate length does not match extension degree",
            });
        }
        Ok(Function::from_parts(
            Arc::clone(&self.inner),
            FunctionVal::Simple(elem),
        ))
    }
}

impl<F: FieldBuffer> From<SimpleExtension<F>> for FunctionField<F> {
    fn from(ext: SimpleExtension<F>) -> Self {
        Self::from_inner(ext.inner)
    }
}
