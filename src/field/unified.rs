//! Concrete `FunctionField<F>` handle over the three peer presentations
//! (`RationalField`, `SimpleExtension`, `RecursiveTower`) sharing `Arc`
//! identity provenance (`X8`).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, Field, FieldBuffer, FieldElem};
use poly_ring::poly::{BivariatePolynomial, Polynomial};

use crate::differential::{Differential, DifferentialSpace};
use crate::divisor::Divisor;
use crate::error::Error;
use crate::field::rational::RationalField;
use crate::field::simple::SimpleExtension;
use crate::field::tower::RecursiveTower;
use crate::function::rational::RationalFunction;
use crate::function::simple::SimpleElement;
use crate::function::tower::TowerElement;
use crate::function::{Function, FunctionVal};
use crate::geometry::{checked_add, checked_mul, try_reserve_vec};
use crate::identity::{FieldToken, assert_same_field};
use crate::order::{MonicEquation, Order, PrimeIdealData};
use crate::params::Limits;
use crate::place::key::{BasePrimeKey, GenValueKey, PlaceKey};
use crate::place::place::{Place, PlaceBranch, RationalPlace};
use crate::place::residue::ResidueField;
use crate::place::{LocalParameter, Valuation};
use crate::space::{OnePointBasis, RiemannRochSpace};
use crate::tower_rr::{CompiledTowerStep, split_tower_fibre};

#[derive(Debug)]
pub(crate) struct RationalFieldData<F: FieldBuffer> {
    pub(crate) _marker: core::marker::PhantomData<fn() -> F>,
}

#[derive(Debug)]
pub(crate) struct SimpleFieldData<F: FieldBuffer> {
    pub(crate) user_equation: BivariatePolynomial<F>,
    pub(crate) monic_eq: MonicEquation<F>,
    pub(crate) leading_y_coeff: Polynomial<F>,
    pub(crate) k_inf: usize,
    pub(crate) finite_order: Order<F>,
    pub(crate) infinite_order: Order<F>,
    pub(crate) discriminant: Polynomial<F>,
}

#[derive(Debug)]
pub(crate) struct TowerFieldData<F: FieldBuffer> {
    pub(crate) level: usize,
    pub(crate) steps: Vec<CompiledTowerStep<F>>,
    pub(crate) genera_by_level: Vec<usize>,
    pub(crate) ramified_base_primes: Vec<Polynomial<F>>,
    /// Subfield handles for levels `0..level` (`subfields[l]` is `K_l`).
    pub(crate) subfields: Vec<Arc<FieldInner<F>>>,
}

#[derive(Debug)]
pub(crate) enum FieldRep<F: FieldBuffer> {
    Rational(RationalFieldData<F>),
    Simple(Box<SimpleFieldData<F>>),
    Tower(TowerFieldData<F>),
}

#[derive(Debug)]
pub(crate) struct FieldInner<F: FieldBuffer> {
    pub(crate) token: FieldToken,
    pub(crate) genus: usize,
    pub(crate) infinite_places: Vec<Place<F>>,
    pub(crate) rep: FieldRep<F>,
}

/// Concrete handle to a certified separable algebraic function field `K/Fq`
/// with exact full constant field `Fq`.
///
/// Wraps an `Arc`-shared presentation (`RationalField`, `SimpleExtension`, or
/// `RecursiveTower`) so downstream crates parameterize solely by
/// `<F: FieldBuffer>` (`X8`) while preserving distinct peer types via `From`
/// and `.as_rational()` / `.as_simple()` / `.as_tower()`.
#[derive(Clone)]
pub struct FunctionField<F: FieldBuffer> {
    pub(crate) inner: Arc<FieldInner<F>>,
}

impl<F: FieldBuffer> fmt::Debug for FunctionField<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match &self.inner.rep {
            FieldRep::Rational(_) => "Rational",
            FieldRep::Simple(_) => "Simple",
            FieldRep::Tower(_) => "Tower",
        };
        f.debug_struct("FunctionField")
            .field("base_field", &F::NAME)
            .field("presentation", &kind)
            .field("genus", &self.inner.genus)
            .field("extension_degree", &self.extension_degree())
            .finish()
    }
}

impl<F: FieldBuffer> PartialEq for FunctionField<F> {
    fn eq(&self, other: &Self) -> bool {
        self.inner.token.same(&other.inner.token)
    }
}

impl<F: FieldBuffer> Eq for FunctionField<F> {}

impl<F: FieldBuffer> FunctionField<F> {
    pub(crate) fn from_inner(inner: Arc<FieldInner<F>>) -> Self {
        Self { inner }
    }

    pub(crate) fn field_token(&self) -> &FieldToken {
        &self.inner.token
    }

    /// Exact genus `g(K)` of the smooth projective model.
    #[must_use]
    pub fn genus(&self) -> usize {
        self.inner.genus
    }

    /// Extension degree `[K : Fq(x)]` over the separating rational subfield.
    #[must_use]
    pub fn extension_degree(&self) -> usize {
        match &self.inner.rep {
            FieldRep::Rational(_) => 1,
            FieldRep::Simple(s) => s.monic_eq.degree,
            FieldRep::Tower(t) => t.steps[..t.level]
                .iter()
                .fold(1_usize, |acc, s| acc.saturating_mul(s.degree)),
        }
    }

    /// Whether this field is presented as a [`RationalField`].
    #[must_use]
    pub fn is_rational(&self) -> bool {
        matches!(self.inner.rep, FieldRep::Rational(_))
    }

    /// Inspect as a [`RationalField`] sharing the same field identity.
    #[must_use]
    pub fn as_rational(&self) -> Option<RationalField<F>> {
        matches!(self.inner.rep, FieldRep::Rational(_))
            .then(|| RationalField::from_inner(Arc::clone(&self.inner)))
    }

    /// Inspect as a [`SimpleExtension`] sharing the same field identity.
    #[must_use]
    pub fn as_simple(&self) -> Option<SimpleExtension<F>> {
        matches!(self.inner.rep, FieldRep::Simple(_))
            .then(|| SimpleExtension::from_inner(Arc::clone(&self.inner)))
    }

    /// Inspect as a [`RecursiveTower`] sharing the same field identity.
    #[must_use]
    pub fn as_tower(&self) -> Option<RecursiveTower<F>> {
        matches!(self.inner.rep, FieldRep::Tower(_))
            .then(|| RecursiveTower::from_inner(Arc::clone(&self.inner)))
    }

    /// Non-panicking field provenance check against another `FunctionField`.
    #[must_use]
    pub fn same_field(&self, other: &Self) -> bool {
        self.inner.token.same(&other.inner.token)
    }

    /// Non-panicking check whether `place` belongs to this field.
    #[must_use]
    pub fn owns_place(&self, place: &Place<F>) -> bool {
        self.inner.token.same(place.field_token())
    }

    /// Non-panicking check whether `func` belongs to this field.
    #[must_use]
    pub fn owns_function(&self, func: &Function<F>) -> bool {
        self.inner.token.same(func.field_token())
    }

    /// Non-panicking check whether `divisor` belongs to this field.
    #[must_use]
    pub fn owns_divisor(&self, divisor: &Divisor<F>) -> bool {
        self.inner.token.same(divisor.field_token())
    }

    /// The zero function `0 in K`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn zero(&self) -> Result<Function<F>, Error> {
        let val = match &self.inner.rep {
            FieldRep::Rational(_) => FunctionVal::Rational(RationalFunction::zero()?),
            FieldRep::Simple(s) => {
                let n = s.monic_eq.degree;
                let mut coeffs = try_reserve_vec(n, "simple zero")?;
                for _ in 0..n {
                    coeffs.push(RationalFunction::zero()?);
                }
                FunctionVal::Simple(SimpleElement::from_coefficients(coeffs)?)
            }
            FieldRep::Tower(t) => FunctionVal::Tower(TowerElement::zero(t.level)),
        };
        Ok(Function::from_parts(Arc::clone(&self.inner), val))
    }

    /// The multiplicative identity `1 in K`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn one(&self) -> Result<Function<F>, Error> {
        self.constant(Elem::<F>::ONE)
    }

    /// Embed a constant `c in Fq` into `K`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn constant(&self, c: Elem<F>) -> Result<Function<F>, Error> {
        self.from_rational_function(RationalFunction::constant(c)?)
    }

    /// The separating element `x in K` (`x_0` for a recursive tower).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn x(&self) -> Result<Function<F>, Error> {
        self.from_rational_function(RationalFunction::variable()?)
    }

    /// Embed a rational function `r(x) in Fq(x)` into `K`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn from_rational_function(&self, r: RationalFunction<F>) -> Result<Function<F>, Error> {
        let val = match &self.inner.rep {
            FieldRep::Rational(_) => FunctionVal::Rational(r),
            FieldRep::Simple(s) => {
                let n = s.monic_eq.degree;
                let mut coeffs = try_reserve_vec(n, "simple rational embed")?;
                coeffs.push(r);
                for _ in 1..n {
                    coeffs.push(RationalFunction::zero()?);
                }
                FunctionVal::Simple(SimpleElement::from_coefficients(coeffs)?)
            }
            FieldRep::Tower(t) => FunctionVal::Tower(TowerElement::from_rational(t.level, r)?),
        };
        Ok(Function::from_parts(Arc::clone(&self.inner), val))
    }

    /// The zero divisor on this function field.
    #[must_use]
    pub fn zero_divisor(&self) -> Divisor<F> {
        Divisor::zero(self)
    }

    /// All places lying over the infinite place `(1/x)` of `Fq(x)` in canonical
    /// `PlaceKey` order.
    #[must_use]
    pub fn infinite_places(&self) -> &[Place<F>] {
        &self.inner.infinite_places
    }

    /// All places lying over the finite degree-1 prime `x - alpha` in canonical
    /// `PlaceKey` order.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on allocation or resource-limit failure.
    pub fn places_above_x(&self, alpha: Elem<F>) -> Result<Vec<Place<F>>, Error> {
        let prime = Polynomial::from_coefficients(&[alpha.neg(), Elem::<F>::ONE])?;
        self.places_over_validated(&prime, Limits::default())
    }

    /// All places lying over a monic irreducible finite prime `prime(x) in Fq[x]`
    /// in canonical `PlaceKey` order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolynomial`] if `prime` is not monic irreducible
    /// of positive degree, or [`Error::ResourceLimit`] if place degrees exceed
    /// `limits`.
    pub fn places_over(
        &self,
        prime: &Polynomial<F>,
        limits: Limits,
    ) -> Result<Vec<Place<F>>, Error> {
        let Some(deg) = prime.degree() else {
            return Err(Error::InvalidPolynomial {
                reason: "base prime cannot be zero",
            });
        };
        if deg == 0 || !prime.leading_coefficient().is_some_and(FieldElem::is_one) {
            return Err(Error::InvalidPolynomial {
                reason: "base prime must be monic of positive degree",
            });
        }
        limits.check_place_degree(deg)?;
        let factors = crate::geometry::factor_checked(prime, "base prime irreducibility check")?;
        if factors.len() != 1 || factors[0].multiplicity != 1 {
            return Err(Error::InvalidPolynomial {
                reason: "base polynomial is not irreducible over Fq",
            });
        }
        self.places_over_validated(prime, limits)
    }

    pub(crate) fn places_over_validated(
        &self,
        prime: &Polynomial<F>,
        limits: Limits,
    ) -> Result<Vec<Place<F>>, Error> {
        let deg = prime.degree().expect("validated positive degree");
        match &self.inner.rep {
            FieldRep::Rational(_) => {
                limits.check_place_degree(deg)?;
                Ok(vec![build_rational_finite_place(
                    self.field_token(),
                    prime,
                )?])
            }
            FieldRep::Simple(s) => {
                let primes = s.finite_order.split_prime(prime)?;
                build_simple_fibre_places(self.field_token(), s, false, primes, limits)
            }
            FieldRep::Tower(t) => {
                split_tower_fibre(&t.steps, t.level, Some(prime), self.field_token(), limits)
            }
        }
    }

    /// Lazily enumerate all degree-1 (rational) places of this function field in
    /// canonical `PlaceKey` order (finite places ordered by `alpha.to_index()`,
    /// followed by rational infinite places).
    ///
    /// Fails closed with [`Error::ResourceLimit`] when `F::ORDER` or the
    /// discovered place count exceeds `limits.max_places()` (preventing sweeps
    /// over large prime fields such as `Mersenne31` or `Goldilocks`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`] if `F::ORDER` or the place count exceeds
    /// `limits.max_places()`.
    ///
    /// # Panics
    ///
    /// Never panics for a valid field.
    pub fn rational_places(&self, limits: Limits) -> Result<Vec<RationalPlace<F>>, Error> {
        let q = <F as Field>::ORDER;
        if q > limits.max_places() as u128 {
            return Err(Error::ResourceLimit {
                resource: "place enumeration base field order",
                required: usize::try_from(q).unwrap_or(usize::MAX),
                limit: limits.max_places(),
            });
        }
        let mut out: Vec<RationalPlace<F>> = Vec::new();
        for idx in 0..q {
            let alpha = Elem::<F>::from_index(idx).expect("index below field order");
            let fibre = self.places_above_x(alpha)?;
            for pl in fibre {
                if let Some(rp) = pl.try_into_rational() {
                    out.push(rp);
                    limits.check_places(out.len())?;
                }
            }
        }
        for pl in &self.inner.infinite_places {
            if let Some(rp) = pl.as_rational() {
                out.push(rp);
                limits.check_places(out.len())?;
            }
        }
        out.sort_by(|a, b| a.key().cmp(b.key()));
        Ok(out)
    }

    /// Lazily enumerate all places of exact total degree `degree >= 1` in
    /// canonical `PlaceKey` order, bounded by `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `degree == 0`, or
    /// [`Error::ResourceLimit`] when the degree or base-prime search exceeds
    /// `limits`.
    pub fn places_of_degree(&self, degree: usize, limits: Limits) -> Result<Vec<Place<F>>, Error> {
        if degree == 0 {
            return Err(Error::InvalidCurveParameters {
                reason: "place degree must be >= 1",
            });
        }
        limits.check_place_degree(degree)?;
        if degree == 1 {
            return Ok(self
                .rational_places(limits)?
                .into_iter()
                .map(RationalPlace::into_place)
                .collect());
        }
        // Any finite place of total degree `degree` lies over a monic irreducible
        // base prime `p(x)` whose degree `dp` divides `degree`!
        let mut out = Vec::new();
        for dp in 1..=degree {
            if !degree.is_multiple_of(dp) {
                continue;
            }
            let base_primes = enumerate_monic_irreducibles::<F>(dp, limits)?;
            for p in &base_primes {
                let fibre = self.places_over_validated(p, limits)?;
                for pl in fibre {
                    if pl.degree() == degree {
                        out.push(pl);
                        limits.check_places(out.len())?;
                    }
                }
            }
        }
        for pl in &self.inner.infinite_places {
            if pl.degree() == degree {
                out.push(pl.clone());
                limits.check_places(out.len())?;
            }
        }
        out.sort_by(|a, b| a.key().cmp(b.key()));
        Ok(out)
    }

    /// Canonical uniformizing parameter `t_P` (`v_P(t_P) = 1`) at a rational
    /// place `place`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` does not belong to this field (`E3`).
    #[track_caller]
    pub fn canonical_parameter(
        &self,
        place: &RationalPlace<F>,
    ) -> Result<LocalParameter<F>, Error> {
        assert_same_field(
            "FunctionField::canonical_parameter",
            self.field_token(),
            place.as_place().field_token(),
        );
        Ok(LocalParameter::canonical(place.clone()))
    }

    /// Construct a custom local parameter from any function `uniformizer` with
    /// exact valuation `v_P(uniformizer) == 1` at `place`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `v_P(uniformizer) != 1`.
    ///
    /// # Panics
    ///
    /// Panics if `place` or `uniformizer` belongs to a different field (`E3`).
    #[track_caller]
    pub fn custom_parameter(
        &self,
        place: &RationalPlace<F>,
        uniformizer: &Function<F>,
    ) -> Result<LocalParameter<F>, Error> {
        assert_same_field(
            "FunctionField::custom_parameter",
            self.field_token(),
            place.as_place().field_token(),
        );
        assert_same_field(
            "FunctionField::custom_parameter",
            self.field_token(),
            uniformizer.field_token(),
        );
        if uniformizer.valuation(place.as_place())? != Valuation::Finite(1) {
            return Err(Error::InvalidCurveParameters {
                reason: "local parameter must have valuation 1 at place",
            });
        }
        let amb = uniformizer.to_ambient_vec()?;
        Ok(LocalParameter::custom(place.clone(), amb))
    }

    /// Return the presentation's canonical uniformizer `t_P in K` (`v_P(t_P) == 1`)
    /// as a global [`Function`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different field (`E3`).
    #[track_caller]
    pub fn uniformizer(&self, place: &Place<F>) -> Result<Function<F>, Error> {
        assert_same_field(
            "FunctionField::uniformizer",
            self.field_token(),
            place.field_token(),
        );
        match (&self.inner.rep, &place.inner.branch) {
            (FieldRep::Rational(_), PlaceBranch::Rational { base_prime }) => match base_prime {
                None => self.from_rational_function(RationalFunction::variable()?.inv()?),
                Some(p) => {
                    self.from_rational_function(RationalFunction::from_polynomial(p.clone())?)
                }
            },
            (
                FieldRep::Simple(s),
                PlaceBranch::Simple {
                    is_infinite,
                    prime_data,
                    ..
                },
            ) => {
                let one_poly = Polynomial::one()?;
                if *is_infinite {
                    // Convert infinite order uniformizer in Z = u^{k_inf} Y (with u = 1/x)
                    // back to user y-coordinates over Fq(x)!
                    let (z_num, z_den) = s
                        .infinite_order
                        .omega_to_y(&prime_data.uniformizer_omega, &one_poly)?;
                    let elem =
                        z_fraction_to_simple_element(&z_num, &z_den, s.k_inf, &s.leading_y_coeff)?;
                    Ok(Function::from_parts(
                        Arc::clone(&self.inner),
                        FunctionVal::Simple(elem),
                    ))
                } else {
                    let (y_num, y_den) = s
                        .finite_order
                        .omega_to_y(&prime_data.uniformizer_omega, &one_poly)?;
                    let elem = SimpleElement::from_internal_y(&y_num, &y_den, &s.leading_y_coeff)?;
                    Ok(Function::from_parts(
                        Arc::clone(&self.inner),
                        FunctionVal::Simple(elem),
                    ))
                }
            }
            (FieldRep::Tower(t), PlaceBranch::Tower { steps: hist, .. }) => {
                // Find a simple global uniformizer for the tower place:
                // - If e(P | P_0) == 1, the base uniformizer (1/x_0 or p(x_0)) has v_P == 1!
                // - If the top step is GS96 infinity (v(x_m) == -1), 1/x_m has v_P == 1!
                // - Otherwise combine base uniformizer t_0 and x_m via Bezout a*e + b*v = 1
                //   (or step-by-step search in the tower generators).
                let e_tot = place.ramification_index();
                let base_u = match place.base_prime() {
                    None => self.from_rational_function(RationalFunction::variable()?.inv()?)?,
                    Some(p) => {
                        self.from_rational_function(RationalFunction::from_polynomial(p.clone())?)?
                    }
                };
                if e_tot == 1 {
                    return Ok(base_u);
                }
                if let Some(last) = hist.last()
                    && last.valuation_gen == -1
                {
                    let xm = Function::from_parts(
                        Arc::clone(&self.inner),
                        FunctionVal::Tower(TowerElement::generator(t.level, t.level)?),
                    );
                    return xm.inv();
                }
                if let Some(last) = hist.last()
                    && last.valuation_gen == 1
                {
                    return Ok(Function::from_parts(
                        Arc::clone(&self.inner),
                        FunctionVal::Tower(TowerElement::generator(t.level, t.level)?),
                    ));
                }
                // General fallback: check monomials in x_0, x_1, ..., x_m with valuation 1.
                for lvl in (1..=t.level).rev() {
                    let g = Function::from_parts(
                        Arc::clone(&self.inner),
                        FunctionVal::Tower(TowerElement::generator(t.level, lvl)?),
                    );
                    if let Valuation::Finite(v) = g.valuation(place)? {
                        if v == 1 {
                            return Ok(g);
                        }
                        if v == -1 {
                            return g.inv();
                        }
                        if let Some((a, b)) = bezout_one(i64::try_from(e_tot).unwrap_or(1), v) {
                            let p1 = base_u.pow(a)?;
                            let p2 = g.pow(b)?;
                            let cand = p1.mul(&p2)?;
                            if cand.valuation(place)? == Valuation::Finite(1) {
                                return Ok(cand);
                            }
                        }
                    }
                }
                Err(Error::InvalidTower {
                    level: t.level,
                    reason: "could not construct global uniformizer for tower place",
                })
            }
            _ => unreachable!("place branch matches owning field presentation"),
        }
    }

    /// Wild-exact canonical divisor `W_x = (dx) = Diff(K / Fq(x)) - 2 * (x)_inf`
    /// of degree `2g - 2`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on factorization or resource failure.
    pub fn canonical_divisor(&self) -> Result<Divisor<F>, Error> {
        let mut terms: Vec<(Place<F>, i64)> = Vec::new();
        match &self.inner.rep {
            FieldRep::Rational(_) => {
                terms.push((self.inner.infinite_places[0].clone(), -2));
            }
            FieldRep::Simple(s) => {
                // Finite different primes divide the equation discriminant.
                if s.discriminant.degree().is_some_and(|d| d >= 1) {
                    let factors = crate::geometry::factor_checked(
                        &s.discriminant,
                        "canonical divisor discriminant factorization",
                    )?;
                    for irr in factors {
                        let fibre = self.places_over_validated(&irr.factor, Limits::default())?;
                        for pl in fibre {
                            let d = pl.different_exponent();
                            if d > 0 {
                                terms.push((pl, i64::try_from(d).unwrap_or(0)));
                            }
                        }
                    }
                }
                // Infinite places contribute d(P | inf) - 2 * e(P | inf).
                for pl in &self.inner.infinite_places {
                    let d = i64::try_from(pl.different_exponent()).unwrap_or(0);
                    let e = i64::try_from(pl.ramification_index()).unwrap_or(1);
                    let coeff = d - 2 * e;
                    if coeff != 0 {
                        terms.push((pl.clone(), coeff));
                    }
                }
            }
            FieldRep::Tower(t) => {
                for p in &t.ramified_base_primes {
                    let fibre = self.places_over_validated(p, Limits::default())?;
                    for pl in fibre {
                        let d = pl.different_exponent();
                        if d > 0 {
                            terms.push((pl, i64::try_from(d).unwrap_or(0)));
                        }
                    }
                }
                for pl in &self.inner.infinite_places {
                    let d = i64::try_from(pl.different_exponent()).unwrap_or(0);
                    let e = i64::try_from(pl.ramification_index()).unwrap_or(1);
                    let coeff = d - 2 * e;
                    if coeff != 0 {
                        terms.push((pl.clone(), coeff));
                    }
                }
            }
        }
        Divisor::from_terms(self, terms)
    }

    /// Compute the Riemann–Roch space `L(divisor)` with canonical `X7`
    /// presentation-ambient flag RREF basis.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if resource limits or algebra bounds are exceeded.
    ///
    /// # Panics
    ///
    /// Panics if `divisor` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn riemann_roch_space(
        &self,
        divisor: &Divisor<F>,
        limits: Limits,
    ) -> Result<RiemannRochSpace<F>, Error> {
        assert_same_field(
            "FunctionField::riemann_roch_space",
            self.field_token(),
            divisor.field_token(),
        );
        RiemannRochSpace::compute(self, divisor, limits)
    }

    /// Compute the space of differentials `Omega(divisor) = L(W_x - divisor) dx`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on resource-limit or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `divisor` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn differential_space(
        &self,
        divisor: &Divisor<F>,
        limits: Limits,
    ) -> Result<DifferentialSpace<F>, Error> {
        assert_same_field(
            "FunctionField::differential_space",
            self.field_token(),
            divisor.field_token(),
        );
        DifferentialSpace::compute(self, divisor, limits)
    }

    /// Construct the differential `coeff * dx`.
    ///
    /// # Panics
    ///
    /// Panics if `coeff` belongs to a different function field (`E3`).
    #[must_use]
    #[track_caller]
    pub fn differential(&self, coeff: Function<F>) -> Differential<F> {
        assert_same_field(
            "FunctionField::differential",
            self.field_token(),
            coeff.field_token(),
        );
        Differential::from_function(coeff)
    }

    /// Build a one-point Apéry basis at rational `pole` up to `max_pole_order`
    /// exporting `order-domain` numerical semigroup and Apéry algebra structures.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid parameters or resource limits.
    ///
    /// # Panics
    ///
    /// Panics if `pole` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn one_point_basis(
        &self,
        pole: RationalPlace<F>,
        max_pole_order: usize,
        limits: Limits,
    ) -> Result<OnePointBasis<F>, Error> {
        assert_same_field(
            "FunctionField::one_point_basis",
            self.field_token(),
            pole.as_place().field_token(),
        );
        OnePointBasis::compute(self, pole, max_pole_order, limits)
    }
}

/// Build the finite place `P_p` of `Fq(x)` for a validated monic irreducible `p(x)`.
pub(crate) fn build_rational_finite_place<F: FieldBuffer>(
    token: &FieldToken,
    prime: &Polynomial<F>,
) -> Result<Place<F>, Error> {
    let deg = prime.degree().expect("prime has positive degree");
    let modulus = if deg == 1 {
        Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?
    } else {
        prime.clone()
    };
    let rat_gens = if deg == 1 {
        vec![GenValueKey::Finite(prime.coefficient(0).neg().to_index())]
    } else {
        Vec::new()
    };
    let key = PlaceKey {
        base: BasePrimeKey::from_monic_prime(prime),
        residue_degree: 1,
        rational_generators: rat_gens,
        ramification_index: 1,
        branch_rref: Vec::new(),
    };
    let rf = ResidueField::new(token.clone(), key.clone(), modulus)?;
    Ok(Place::new(
        token.clone(),
        key,
        deg,
        1,
        1,
        0,
        rf,
        PlaceBranch::Rational {
            base_prime: Some(prime.clone()),
        },
    ))
}

/// Build the infinite place `P_inf` of `Fq(x)`.
pub(crate) fn build_rational_infinite_place<F: FieldBuffer>(
    token: &FieldToken,
) -> Result<Place<F>, Error> {
    let modulus = Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
    let key = PlaceKey {
        base: BasePrimeKey::Infinite,
        residue_degree: 1,
        rational_generators: vec![GenValueKey::Pole(1)],
        ramification_index: 1,
        branch_rref: Vec::new(),
    };
    let rf = ResidueField::new(token.clone(), key.clone(), modulus)?;
    Ok(Place::new(
        token.clone(),
        key,
        1,
        1,
        1,
        0,
        rf,
        PlaceBranch::Rational { base_prime: None },
    ))
}

/// Construct canonically sorted `Place<F>` handles for one fibre of a
/// `SimpleExtension` (either finite above `p(x)` or infinite above `u = 1/x`).
#[allow(clippy::too_many_lines)]
pub(crate) fn build_simple_fibre_places<F: FieldBuffer>(
    token: &FieldToken,
    s: &SimpleFieldData<F>,
    is_infinite: bool,
    primes: Vec<PrimeIdealData<F>>,
    limits: Limits,
) -> Result<Vec<Place<F>>, Error> {
    let is_sole = primes.len() == 1;
    let n = s.monic_eq.degree;
    let order = if is_infinite {
        &s.infinite_order
    } else {
        &s.finite_order
    };

    // Express user generator `y` in `order`'s omega-basis so we can build
    // canonical `GenValueKey` for degree-1 places (`X7`).
    let (y_w_num, y_w_den) = if is_infinite {
        // Z = u^{k_inf} Y = u^{k_inf} c_n(1/u) y => y = u^{deg(c_n) - k_inf} Z / rev_cn(u).
        let deg_cn = s.leading_y_coeff.degree().unwrap_or(0);
        let mut rev = vec![Elem::<F>::ZERO; deg_cn + 1];
        for k in 0..=deg_cn {
            rev[deg_cn - k] = s.leading_y_coeff.coefficient(k);
        }
        let rev_cn = Polynomial::from_coefficients(&rev)?;
        let mut z_num = vec![Polynomial::zero(); n];
        let mut z_den = rev_cn;
        if n > 1 {
            if deg_cn >= s.k_inf {
                z_num[1] = Polynomial::one()?.shifted(deg_cn - s.k_inf)?;
            } else {
                z_num[1] = Polynomial::one()?;
                z_den = z_den.shifted(s.k_inf - deg_cn)?;
            }
        } else {
            // n == 1: Z = -b_0(u)
            let neg_b0 = s.infinite_order.eq.coeffs[0].negated();
            if deg_cn >= s.k_inf {
                z_num[0] = neg_b0.shifted(deg_cn - s.k_inf)?;
            } else {
                z_num[0] = neg_b0;
                z_den = z_den.shifted(s.k_inf - deg_cn)?;
            }
        }
        order.y_to_omega(&z_num, &z_den)?
    } else {
        // y = Y / c_n(x).
        let mut y_num = vec![Polynomial::zero(); n];
        if n > 1 {
            y_num[1] = Polynomial::one()?;
        } else {
            // n == 1: y = -a_0 / c_n
            y_num[0] = s.monic_eq.coeffs[0].negated();
        }
        order.y_to_omega(&y_num, &s.leading_y_coeff)?
    };

    // Also express Y in finite omega-basis for unramified Newton anchor check!
    let mut y_tilde_num = vec![Polynomial::zero(); n];
    if n > 1 {
        y_tilde_num[1] = Polynomial::one()?;
    } else {
        y_tilde_num[0] = s.monic_eq.coeffs[0].negated();
    }
    let (yt_w_num, yt_w_den) = if is_infinite {
        (Vec::new(), Polynomial::one()?)
    } else {
        order.y_to_omega(&y_tilde_num, &Polynomial::one()?)?
    };

    let mut out = try_reserve_vec(primes.len(), "simple fibre places")?;
    for pdata in primes {
        limits.check_place_degree(pdata.total_degree)?;
        let base_key = if is_infinite {
            BasePrimeKey::Infinite
        } else {
            BasePrimeKey::from_monic_prime(&pdata.base_prime)
        };

        let mut rat_gens = Vec::new();
        let mut newton_anchor = None;
        if pdata.total_degree == 1 {
            // Generator 0: x
            if is_infinite {
                rat_gens.push(GenValueKey::Pole(pdata.ramification_index as u64));
            } else {
                let alpha = pdata.base_prime.coefficient(0).neg();
                rat_gens.push(GenValueKey::Finite(alpha.to_index()));
            }
            // Generator 1: user y
            match order.valuation_omega(&pdata, &y_w_num, &y_w_den)? {
                Some(v) if v < 0 => rat_gens.push(GenValueKey::Pole(v.unsigned_abs())),
                None => rat_gens.push(GenValueKey::Finite(Elem::<F>::ZERO.to_index())),
                Some(_) => {
                    let val = order
                        .evaluate_omega_at_prime(&pdata, &y_w_num, &y_w_den)?
                        .map_or(Elem::<F>::ZERO, |p| p.coefficient(0));
                    rat_gens.push(GenValueKey::Finite(val.to_index()));
                }
            }

            // Check unramified rational Newton fast path:
            // finite degree-1, e == 1, c_n(alpha) != 0, and (df_tilde/dY)(alpha, Y(P)) != 0!
            if !is_infinite && pdata.ramification_index == 1 {
                let alpha = pdata.base_prime.coefficient(0).neg();
                if !s.leading_y_coeff.evaluate(alpha).is_zero()
                    && let Some(yt_poly) =
                        order.evaluate_omega_at_prime(&pdata, &yt_w_num, &yt_w_den)?
                {
                    let beta = yt_poly.coefficient(0);
                    // Evaluate (df_tilde/dY)(alpha, beta).
                    let mut deriv = crate::geometry::elem_from_usize::<F>(n);
                    for j in (1..n).rev() {
                        deriv = deriv.mul(beta);
                        let jf = crate::geometry::elem_from_usize::<F>(j);
                        if !jf.is_zero() {
                            deriv = deriv.add(s.monic_eq.coeffs[j].evaluate(alpha).mul(jf));
                        }
                    }
                    if !deriv.is_zero() {
                        newton_anchor = Some((alpha, beta));
                    }
                }
            }
        }

        let key = PlaceKey {
            base: base_key,
            residue_degree: pdata.residue_degree,
            rational_generators: rat_gens,
            ramification_index: pdata.ramification_index,
            branch_rref: pdata.rref_key.clone(),
        };
        let rf = ResidueField::new(token.clone(), key.clone(), pdata.residue_modulus.clone())?;
        let place = Place::new(
            token.clone(),
            key,
            pdata.total_degree,
            pdata.ramification_index,
            pdata.residue_degree,
            pdata.different_exponent,
            rf,
            PlaceBranch::Simple {
                is_infinite,
                prime_data: pdata,
                is_sole_in_fibre: is_sole,
                newton_anchor,
            },
        );
        out.push(place);
    }
    out.sort_by(|a, b| a.key().cmp(b.key()));
    Ok(out)
}

/// Convert an infinite-order element `(z_num(u), z_den(u))` in `Z = u^{k_inf} Y`
/// (`u = 1/x`) into a `SimpleElement` in user `y`-coordinates over `Fq(x)`.
pub(crate) fn z_fraction_to_simple_element<F: FieldBuffer>(
    z_num: &[Polynomial<F>],
    z_den: &Polynomial<F>,
    k_inf: usize,
    leading_y_coeff: &Polynomial<F>,
) -> Result<SimpleElement<F>, Error> {
    let n = z_num.len();
    // Each term is (z_num[j](1/x) / z_den(1/x)) * x^{-j * k_inf} * Y^j.
    // Multiply num and den by x^M where M = max(deg(z_den), max_j(deg(z_num[j]) + j * k_inf)).
    let mut m = z_den.degree().unwrap_or(0);
    for (j, p) in z_num.iter().enumerate() {
        if let Some(d) = p.degree() {
            m = m.max(d + j * k_inf);
        }
    }
    let flip = |poly: &Polynomial<F>, shift: usize| -> Result<Polynomial<F>, Error> {
        let Some(deg) = poly.degree() else {
            return Ok(Polynomial::zero());
        };
        let mut coeffs = vec![Elem::<F>::ZERO; shift + 1];
        for i in 0..=deg {
            let c = poly.coefficient(i);
            if !c.is_zero() {
                coeffs[shift - i] = c;
            }
        }
        Ok(Polynomial::from_coefficients(&coeffs)?)
    };
    let y_den = flip(z_den, m)?;
    let mut y_num = try_reserve_vec(n, "infinite to finite Y num")?;
    for (j, p) in z_num.iter().enumerate() {
        if p.is_zero() {
            y_num.push(Polynomial::zero());
        } else {
            y_num.push(flip(p, m - j * k_inf)?);
        }
    }
    SimpleElement::from_internal_y(&y_num, &y_den, leading_y_coeff)
}

/// Enumerate all monic irreducible polynomials of exact degree `deg >= 1` over `Fq`,
/// respecting `limits.max_places()`.
fn enumerate_monic_irreducibles<F: FieldBuffer>(
    deg: usize,
    limits: Limits,
) -> Result<Vec<Polynomial<F>>, Error> {
    let q = <F as Field>::ORDER;
    let total_monic = crate::geometry::checked_pow_u128(q, u32::try_from(deg).unwrap_or(u32::MAX))
        .ok_or(Error::ResourceLimit {
            resource: "irreducible polynomial search space",
            required: usize::MAX,
            limit: limits.max_places(),
        })?;
    // Guard against huge enumerations (e.g. Mersenne31 / Goldilocks).
    let search_cap = (limits.max_places() as u128).saturating_mul(16).max(65_536);
    if total_monic > search_cap {
        return Err(Error::ResourceLimit {
            resource: "irreducible base prime enumeration",
            required: usize::try_from(total_monic).unwrap_or(usize::MAX),
            limit: limits.max_places(),
        });
    }
    let mut out = Vec::new();
    let mut coeffs = vec![Elem::<F>::ZERO; deg + 1];
    coeffs[deg] = Elem::<F>::ONE;
    for mut code in 0..total_monic {
        for slot in coeffs.iter_mut().take(deg) {
            *slot = Elem::<F>::from_index(code % q).expect("index < ORDER");
            code /= q;
        }
        // Degree >= 2 irreducibles cannot have constant term 0.
        if deg >= 2 && coeffs[0].is_zero() {
            continue;
        }
        let poly = Polynomial::from_coefficients(&coeffs)?;
        let factors =
            crate::geometry::factor_checked(&poly, "irreducible enumeration factorization")?;
        if factors.len() == 1 && factors[0].multiplicity == 1 {
            out.push(poly);
            if out.len() > limits.max_places() {
                return Err(Error::ResourceLimit {
                    resource: "base irreducible primes",
                    required: out.len(),
                    limit: limits.max_places(),
                });
            }
        }
    }
    let _ = (checked_add, checked_mul);
    Ok(out)
}

/// Extended Euclidean algorithm finding `(a, b)` with `a * x + b * y == 1` if `gcd(x, y) == 1`.
fn bezout_one(lhs: i64, rhs: i64) -> Option<(i64, i64)> {
    let (mut old_rem, mut rem) = (lhs, rhs);
    let (mut old_s, mut cur_s) = (1_i64, 0_i64);
    let (mut old_t, mut cur_t) = (0_i64, 1_i64);
    while rem != 0 {
        let quot = old_rem / rem;
        let next_rem = old_rem - quot * rem;
        old_rem = rem;
        rem = next_rem;
        let next_s = old_s - quot * cur_s;
        old_s = cur_s;
        cur_s = next_s;
        let next_t = old_t - quot * cur_t;
        old_t = cur_t;
        cur_t = next_t;
    }
    if old_rem == 1 {
        Some((old_s, old_t))
    } else if old_rem == -1 {
        Some((-old_s, -old_t))
    } else {
        None
    }
}
