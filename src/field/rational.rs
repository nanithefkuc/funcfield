//! First-class genus-0 rational function field `RationalField<F> = Fq(x)`.

use alloc::sync::Arc;
use alloc::vec;
use core::fmt;
use core::marker::PhantomData;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::error::Error;
use crate::field::unified::{
    FieldInner, FieldRep, FunctionField, RationalFieldData, build_rational_finite_place,
    build_rational_infinite_place,
};
use crate::function::rational::RationalFunction;
use crate::function::{Function, FunctionVal};
use crate::identity::FieldToken;
use crate::params::Limits;
use crate::place::{Place, RationalPlace};

/// Concrete genus-0 rational function field `Fq(x)`.
///
/// Serves as the base `F_0` of recursive towers, a closed-form verification
/// baseline, and a peer presentation converting losslessly into
/// [`FunctionField`] via `From` while preserving field provenance.
#[derive(Clone)]
pub struct RationalField<F: FieldBuffer> {
    inner: Arc<FieldInner<F>>,
}

impl<F: FieldBuffer> fmt::Debug for RationalField<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RationalField")
            .field("base_field", &F::NAME)
            .field("genus", &0_usize)
            .finish()
    }
}

impl<F: FieldBuffer> PartialEq for RationalField<F> {
    fn eq(&self, other: &Self) -> bool {
        self.inner.token.same(&other.inner.token)
    }
}

impl<F: FieldBuffer> Eq for RationalField<F> {}

impl<F: FieldBuffer> RationalField<F> {
    pub(crate) fn from_inner(inner: Arc<FieldInner<F>>) -> Self {
        Self { inner }
    }

    /// Construct a fresh rational function field `Fq(x)` with its own identity
    /// token.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn new() -> Result<Self, Error> {
        let token = FieldToken::new();
        let inf = build_rational_infinite_place::<F>(&token)?;
        let inner = Arc::new(FieldInner {
            token,
            genus: 0,
            infinite_places: vec![inf],
            rep: FieldRep::Rational(RationalFieldData {
                _marker: PhantomData,
            }),
        });
        Ok(Self { inner })
    }

    /// Convert into a [`FunctionField`] sharing the exact same provenance.
    #[must_use]
    pub fn as_function_field(&self) -> FunctionField<F> {
        FunctionField::from_inner(Arc::clone(&self.inner))
    }

    /// The unique rational infinite place `P_inf = (1/x)`.
    ///
    /// # Panics
    ///
    /// Never panics for a constructed `RationalField`.
    #[must_use]
    pub fn infinite_place(&self) -> RationalPlace<F> {
        self.inner.infinite_places[0]
            .as_rational()
            .expect("infinite place of P^1 is rational")
    }

    /// The finite rational place `(x - alpha)` for `alpha in Fq`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Never panics for a valid field element.
    pub fn finite_place(&self, alpha: Elem<F>) -> Result<RationalPlace<F>, Error> {
        let prime = Polynomial::from_coefficients(&[alpha.neg(), Elem::<F>::ONE])?;
        let place = build_rational_finite_place(&self.inner.token, &prime)?;
        Ok(place
            .try_into_rational()
            .expect("degree-1 prime defines a rational place"))
    }

    /// The finite place `(p(x))` for a monic irreducible polynomial `prime`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolynomial`] if `prime` is not monic irreducible.
    pub fn place_over(&self, prime: &Polynomial<F>) -> Result<Place<F>, Error> {
        let ff = self.as_function_field();
        let mut places = ff.places_over(prime, Limits::default())?;
        Ok(places.remove(0))
    }

    /// Wrap a [`RationalFunction`] as a [`Function`] owned by this field.
    #[must_use]
    pub fn function(&self, value: RationalFunction<F>) -> Function<F> {
        Function::from_parts(Arc::clone(&self.inner), FunctionVal::Rational(value))
    }
}

impl<F: FieldBuffer> From<RationalField<F>> for FunctionField<F> {
    fn from(field: RationalField<F>) -> Self {
        Self::from_inner(field.inner)
    }
}
