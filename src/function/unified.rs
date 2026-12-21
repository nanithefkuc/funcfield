//! Unified `Function<F>` handle supporting field arithmetic, integrality
//! predicates, valuations, residue evaluations, local Laurent expansions, and
//! exact norm-based principal divisors across all three presentations.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::{ModulusPlan, Polynomial};
use polymat::PolynomialMatrix;

use crate::algebra::solve_linear;
use crate::divisor::Divisor;
use crate::error::Error;
use crate::field::FunctionField;
use crate::field::unified::{FieldInner, FieldRep, SimpleFieldData};
use crate::function::rational::RationalFunction;
use crate::function::simple::SimpleElement;
use crate::function::tower::TowerElement;
use crate::geometry::{
    checked_add_i64, checked_mul, factor_checked, new_modulus_plan, plan_inv_checked,
    to_i64_checked, to_usize_checked, try_reserve_vec,
};
use crate::identity::{FieldToken, assert_same_field};
use crate::order::{Order, PrimeIdealData, lift_quotient_vec, poly_pow, reduce_poly_vec_fraction};
use crate::params::Limits;
use crate::place::jet::{invert_series_in_place, mac_series_in_place, mul_series_in_place};
use crate::place::place::PlaceBranch;
use crate::place::{
    ExpansionWorkspace, LaurentJet, LocalParameter, Place, PlaceValue, RationalPlace, Residue,
    Valuation,
};
use crate::tower_rr::{
    ExtLaurent, compose_series, eval_tower_elems_at_place, tower_div, tower_inv, tower_mul,
};

#[derive(Clone, Debug)]
pub(crate) enum FunctionVal<F: FieldBuffer> {
    Rational(RationalFunction<F>),
    Simple(SimpleElement<F>),
    Tower(TowerElement<F>),
}

impl<F: FieldBuffer> PartialEq for FunctionVal<F> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Rational(a), Self::Rational(b)) => a == b,
            (Self::Simple(a), Self::Simple(b)) => a == b,
            (Self::Tower(a), Self::Tower(b)) => a == b,
            _ => false,
        }
    }
}

impl<F: FieldBuffer> Eq for FunctionVal<F> {}

/// An element `f in K` of a certified algebraic function field `K/Fq`.
///
/// Carries `Arc`-backed field provenance (`E3` panics on cross-field mixing)
/// and provides uniform field arithmetic, integrality checks, valuations,
/// evaluations, Laurent jet expansions, and exact principal divisors across
/// [`crate::field::RationalField`], [`crate::field::SimpleExtension`], and
/// [`crate::field::RecursiveTower`].
#[derive(Clone)]
pub struct Function<F: FieldBuffer> {
    field: Arc<FieldInner<F>>,
    val: FunctionVal<F>,
}

impl<F: FieldBuffer> fmt::Debug for Function<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Function")
            .field("val", &self.val)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> PartialEq for Function<F> {
    fn eq(&self, other: &Self) -> bool {
        self.field.token.same(&other.field.token) && self.val == other.val
    }
}

impl<F: FieldBuffer> Eq for Function<F> {}

impl<F: FieldBuffer> Function<F> {
    pub(crate) fn from_parts(field: Arc<FieldInner<F>>, val: FunctionVal<F>) -> Self {
        Self { field, val }
    }

    pub(crate) fn field_token(&self) -> &FieldToken {
        &self.field.token
    }

    /// Borrow the owning [`FunctionField`].
    #[must_use]
    pub fn field(&self) -> FunctionField<F> {
        FunctionField::from_inner(Arc::clone(&self.field))
    }

    /// Whether `self` and `other` belong to the same function field.
    #[must_use]
    pub fn same_field(&self, other: &Self) -> bool {
        self.field.token.same(&other.field.token)
    }

    /// Whether this function is identically zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        match &self.val {
            FunctionVal::Rational(r) => r.is_zero(),
            FunctionVal::Simple(s) => s.is_zero(),
            FunctionVal::Tower(t) => t.is_zero(),
        }
    }

    /// Whether this function is identically one.
    #[must_use]
    pub fn is_one(&self) -> bool {
        match &self.val {
            FunctionVal::Rational(r) => r.is_one(),
            FunctionVal::Simple(s) => s.is_one(),
            FunctionVal::Tower(t) => t.is_one(),
        }
    }

    /// Return `Some(c)` if this function is a constant in `Fq`.
    #[must_use]
    pub fn as_constant(&self) -> Option<Elem<F>> {
        match &self.val {
            FunctionVal::Rational(r) => r.as_constant(),
            FunctionVal::Simple(s) => s.as_constant(),
            FunctionVal::Tower(t) => t.as_constant(),
        }
    }

    /// Return `Some(&r)` if this function lies in the separating rational
    /// subfield `Fq(x)`.
    #[must_use]
    pub fn as_rational(&self) -> Option<&RationalFunction<F>> {
        match &self.val {
            FunctionVal::Rational(r) => Some(r),
            FunctionVal::Simple(s) => s.as_rational(),
            FunctionVal::Tower(t) => t.as_rational(),
        }
    }

    /// Borrow the underlying [`SimpleElement`] when the owning field is a
    /// [`crate::field::SimpleExtension`].
    #[must_use]
    pub fn as_simple(&self) -> Option<&SimpleElement<F>> {
        match &self.val {
            FunctionVal::Simple(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow the underlying [`TowerElement`] when the owning field is a
    /// [`crate::field::RecursiveTower`].
    #[must_use]
    pub fn as_tower(&self) -> Option<&TowerElement<F>> {
        match &self.val {
            FunctionVal::Tower(t) => Some(t),
            _ => None,
        }
    }

    /// Extract ambient presentation coordinates (`[r_0]` for rational,
    /// `[r_0, ..., r_{n-1}]` in user `y^j` for simple, mixed-radix product
    /// coordinates for towers) for `X7` canonical normalization.
    pub(crate) fn to_ambient_vec(&self) -> Result<Vec<RationalFunction<F>>, Error> {
        match (&self.field.rep, &self.val) {
            (FieldRep::Rational(_), FunctionVal::Rational(r)) => Ok(vec![r.clone()]),
            (FieldRep::Simple(_), FunctionVal::Simple(s)) => Ok(s.coefficients().to_vec()),
            (FieldRep::Tower(t), FunctionVal::Tower(tv)) => {
                let degs: Vec<usize> = t.steps[..t.level].iter().map(|s| s.degree).collect();
                tv.to_ambient_vec(&degs)
            }
            _ => unreachable!("function representation matches owning field"),
        }
    }

    /// Reconstruct a `Function` from user-presentation ambient coordinates.
    pub(crate) fn from_ambient_vec(
        field: &FunctionField<F>,
        ambient: Vec<RationalFunction<F>>,
    ) -> Result<Self, Error> {
        let val = match &field.inner.rep {
            FieldRep::Rational(_) => {
                debug_assert_eq!(ambient.len(), 1);
                FunctionVal::Rational(ambient.into_iter().next().expect("len 1"))
            }
            FieldRep::Simple(s) => {
                debug_assert_eq!(ambient.len(), s.monic_eq.degree);
                FunctionVal::Simple(SimpleElement::from_coefficients(ambient)?)
            }
            FieldRep::Tower(t) => {
                let degs: Vec<usize> = t.steps[..t.level].iter().map(|s| s.degree).collect();
                FunctionVal::Tower(TowerElement::from_ambient_vec(&degs, &ambient)?)
            }
        };
        Ok(Self::from_parts(Arc::clone(&field.inner), val))
    }

    /// Return `self + rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different fields (`E3`).
    #[track_caller]
    pub fn add(&self, rhs: &Self) -> Result<Self, Error> {
        assert_same_field("Function::add", self.field_token(), rhs.field_token());
        let val = match (&self.val, &rhs.val) {
            (FunctionVal::Rational(a), FunctionVal::Rational(b)) => {
                FunctionVal::Rational(a.add(b)?)
            }
            (FunctionVal::Simple(a), FunctionVal::Simple(b)) => {
                let mut coeffs = try_reserve_vec(a.degree(), "simple add")?;
                for (ca, cb) in a.coefficients().iter().zip(b.coefficients().iter()) {
                    coeffs.push(ca.add(cb)?);
                }
                FunctionVal::Simple(SimpleElement::from_coefficients(coeffs)?)
            }
            (FunctionVal::Tower(a), FunctionVal::Tower(b)) => FunctionVal::Tower(a.add_raw(b)?),
            _ => unreachable!("same field token guarantees identical representation"),
        };
        Ok(Self::from_parts(Arc::clone(&self.field), val))
    }

    /// Return `self - rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different fields (`E3`).
    #[track_caller]
    pub fn sub(&self, rhs: &Self) -> Result<Self, Error> {
        assert_same_field("Function::sub", self.field_token(), rhs.field_token());
        self.add(&rhs.neg())
    }

    /// Return `-self`.
    ///
    /// # Panics
    ///
    /// Never panics for a valid function.
    #[must_use]
    pub fn neg(&self) -> Self {
        let val = match &self.val {
            FunctionVal::Rational(a) => FunctionVal::Rational(a.neg()),
            FunctionVal::Simple(a) => {
                let coeffs = a.coefficients().iter().map(RationalFunction::neg).collect();
                FunctionVal::Simple(SimpleElement::from_coefficients(coeffs).expect("nonempty"))
            }
            FunctionVal::Tower(a) => FunctionVal::Tower(a.neg_raw()),
        };
        Self::from_parts(Arc::clone(&self.field), val)
    }

    /// Return `c * self`.
    ///
    /// # Panics
    ///
    /// Never panics for a valid function.
    #[must_use]
    pub fn scale(&self, c: Elem<F>) -> Self {
        let val = match &self.val {
            FunctionVal::Rational(a) => FunctionVal::Rational(a.scale(c)),
            FunctionVal::Simple(a) => {
                let coeffs = a.coefficients().iter().map(|r| r.scale(c)).collect();
                FunctionVal::Simple(SimpleElement::from_coefficients(coeffs).expect("nonempty"))
            }
            FunctionVal::Tower(a) => FunctionVal::Tower(a.scale_raw(c)),
        };
        Self::from_parts(Arc::clone(&self.field), val)
    }

    /// Return `self * rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different fields (`E3`).
    #[track_caller]
    pub fn mul(&self, rhs: &Self) -> Result<Self, Error> {
        assert_same_field("Function::mul", self.field_token(), rhs.field_token());
        let val = match (&self.field.rep, &self.val, &rhs.val) {
            (FieldRep::Rational(_), FunctionVal::Rational(a), FunctionVal::Rational(b)) => {
                FunctionVal::Rational(a.mul(b)?)
            }
            (FieldRep::Simple(s), FunctionVal::Simple(a), FunctionVal::Simple(b)) => {
                let (ay, ad) = a.to_internal_y(&s.leading_y_coeff)?;
                let (by, bd) = b.to_internal_y(&s.leading_y_coeff)?;
                let py = s.monic_eq.mul_elements(&ay, &by)?;
                let pd = ad.multiply(&bd)?;
                let (ry, rd) = reduce_poly_vec_fraction(py, pd)?;
                let elem = SimpleElement::from_internal_y(&ry, &rd, &s.leading_y_coeff)?;
                FunctionVal::Simple(elem)
            }
            (FieldRep::Tower(t), FunctionVal::Tower(a), FunctionVal::Tower(b)) => {
                FunctionVal::Tower(tower_mul(&t.steps, t.level, a, b)?)
            }
            _ => unreachable!("same field token guarantees identical representation"),
        };
        Ok(Self::from_parts(Arc::clone(&self.field), val))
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
        let val = match (&self.field.rep, &self.val) {
            (FieldRep::Rational(_), FunctionVal::Rational(a)) => FunctionVal::Rational(a.inv()?),
            (FieldRep::Simple(s), FunctionVal::Simple(a)) => {
                let (ay, ad) = a.to_internal_y(&s.leading_y_coeff)?;
                let (inv_y, inv_d) = invert_in_simple_eq(&s.monic_eq, &ay, &ad)?;
                let elem = SimpleElement::from_internal_y(&inv_y, &inv_d, &s.leading_y_coeff)?;
                FunctionVal::Simple(elem)
            }
            (FieldRep::Tower(t), FunctionVal::Tower(a)) => {
                FunctionVal::Tower(tower_inv(&t.steps, t.level, a)?)
            }
            _ => unreachable!("representation matches field"),
        };
        Ok(Self::from_parts(Arc::clone(&self.field), val))
    }

    /// Return `self / rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DivisionByZero`] when `rhs` is zero.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different fields (`E3`).
    #[track_caller]
    pub fn div(&self, rhs: &Self) -> Result<Self, Error> {
        assert_same_field("Function::div", self.field_token(), rhs.field_token());
        if rhs.is_zero() {
            return Err(Error::DivisionByZero);
        }
        if let (FieldRep::Tower(t), FunctionVal::Tower(a), FunctionVal::Tower(b)) =
            (&self.field.rep, &self.val, &rhs.val)
        {
            let q = tower_div(&t.steps, t.level, a, b)?;
            Ok(Self::from_parts(
                Arc::clone(&self.field),
                FunctionVal::Tower(q),
            ))
        } else {
            let inv = rhs.inv()?;
            self.mul(&inv)
        }
    }

    /// Raise `self` to a signed integer exponent `exp`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DivisionByZero`] when `self` is zero and `exp < 0`.
    pub fn pow(&self, exp: i64) -> Result<Self, Error> {
        if exp == 0 {
            return self.field().one();
        }
        let (base, mut e) = if exp < 0 {
            (self.inv()?, exp.unsigned_abs())
        } else {
            (self.clone(), exp.unsigned_abs())
        };
        let mut acc = self.field().one()?;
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

    /// Whether this function is integral over `Fq[x]` (belongs to the finite
    /// maximal order `O_K`, i.e., has no poles at any finite place).
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on factorization or allocation failure.
    pub fn is_integral(&self) -> Result<bool, Error> {
        if self.is_zero() {
            return Ok(true);
        }
        match (&self.field.rep, &self.val) {
            (FieldRep::Rational(_), FunctionVal::Rational(r)) => Ok(r.is_polynomial()),
            (FieldRep::Simple(s), FunctionVal::Simple(a)) => {
                let (ay, ad) = a.to_internal_y(&s.leading_y_coeff)?;
                let (_wn, wd) = s.finite_order.y_to_omega(&ay, &ad)?;
                Ok(wd.is_one())
            }
            (FieldRep::Tower(t), FunctionVal::Tower(a)) => {
                // Collect every finite base prime where a pole could exist:
                // all denominators in `a` plus all ramified base primes of the tower!
                let mut check_primes: Vec<Polynomial<F>> = t.ramified_base_primes.clone();
                for (_, rf) in a.terms() {
                    if rf.denominator().degree().is_some_and(|d| d >= 1) {
                        let facs = factor_checked(
                            rf.denominator(),
                            "tower integrality denominator factorization",
                        )?;
                        for f in facs {
                            if !check_primes.contains(&f.factor) {
                                check_primes.push(f.factor);
                            }
                        }
                    }
                }
                let ff = self.field();
                for p in &check_primes {
                    let fibre = ff.places_over_validated(p, Limits::default())?;
                    for pl in &fibre {
                        if self.valuation(pl)?.is_pole() {
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            }
            _ => unreachable!("representation matches field"),
        }
    }

    /// Whether this function is regular (integral) at `place`, i.e., `v_P(self) >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on valuation failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn is_integral_at(&self, place: &Place<F>) -> Result<bool, Error> {
        assert_same_field(
            "Function::is_integral_at",
            self.field_token(),
            place.field_token(),
        );
        Ok(self.valuation(place)?.is_regular())
    }

    /// Discrete valuation `v_P(self) in Z union { +infinity }` at `place`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on resource or algebra failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn valuation(&self, place: &Place<F>) -> Result<Valuation, Error> {
        assert_same_field(
            "Function::valuation",
            self.field_token(),
            place.field_token(),
        );
        if self.is_zero() {
            return Ok(Valuation::Infinity);
        }
        match (&self.field.rep, &self.val, &place.inner.branch) {
            (
                FieldRep::Rational(_),
                FunctionVal::Rational(r),
                PlaceBranch::Rational { base_prime },
            ) => match base_prime {
                None => Ok(r
                    .infinity_valuation()
                    .map_or(Valuation::Infinity, Valuation::Finite)),
                Some(p) => Ok(r
                    .prime_valuation(p)?
                    .map_or(Valuation::Infinity, Valuation::Finite)),
            },
            (
                FieldRep::Simple(s),
                FunctionVal::Simple(a),
                PlaceBranch::Simple {
                    is_infinite,
                    prime_data,
                    ..
                },
            ) => {
                let (w_num, w_den) = simple_to_order_omega(s, a, *is_infinite)?;
                let order = if *is_infinite {
                    &s.infinite_order
                } else {
                    &s.finite_order
                };
                Ok(order
                    .valuation_omega(prime_data, &w_num, &w_den)?
                    .map_or(Valuation::Infinity, Valuation::Finite))
            }
            (FieldRep::Tower(t), FunctionVal::Tower(a), PlaceBranch::Tower { .. }) => {
                // Expand with exact pole-order sizing and adaptive cutoff doubling
                // if the function vanishes through the initial cutoff (since `a` is
                // nonzero, its valuation is finite!).
                let mut target_cutoff = 12_i64;
                loop {
                    let (_plan, batch) = eval_tower_elems_at_place(
                        &t.steps,
                        place,
                        core::slice::from_ref(a),
                        target_cutoff,
                    )?;
                    if let Some(v) = batch[0].valuation() {
                        return Ok(Valuation::Finite(v));
                    }
                    target_cutoff =
                        target_cutoff
                            .checked_mul(2)
                            .ok_or(Error::GeometryOverflow {
                                resource: "tower valuation precision",
                            })?;
                    if target_cutoff > 65_536 {
                        return Err(Error::ResourceLimit {
                            resource: "tower valuation precision",
                            required: usize::try_from(target_cutoff).unwrap_or(usize::MAX),
                            limit: 65_536,
                        });
                    }
                }
            }
            _ => unreachable!("place matches owning field"),
        }
    }

    /// Evaluate this function at a closed place `place`, returning either
    /// `PlaceValue::Finite(Residue)` in `kappa(P)` or `PlaceValue::Pole`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on algebra or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn evaluate(&self, place: &Place<F>) -> Result<PlaceValue<Residue<F>>, Error> {
        assert_same_field(
            "Function::evaluate",
            self.field_token(),
            place.field_token(),
        );
        let rf = place.residue_field();
        if self.is_zero() {
            return Ok(PlaceValue::Finite(rf.zero()));
        }
        match (&self.field.rep, &self.val, &place.inner.branch) {
            (
                FieldRep::Rational(_),
                FunctionVal::Rational(r),
                PlaceBranch::Rational { base_prime },
            ) => match base_prime {
                None => {
                    let Some(v) = r.infinity_valuation() else {
                        return Ok(PlaceValue::Finite(rf.zero()));
                    };
                    if v < 0 {
                        return Ok(PlaceValue::Pole);
                    }
                    if v > 0 {
                        return Ok(PlaceValue::Finite(rf.zero()));
                    }
                    let lc_n = r
                        .numerator()
                        .leading_coefficient()
                        .unwrap_or(Elem::<F>::ZERO);
                    let lc_d = r
                        .denominator()
                        .leading_coefficient()
                        .unwrap_or(Elem::<F>::ONE);
                    Ok(PlaceValue::Finite(rf.from_base(lc_n.mul(lc_d.inv()))?))
                }
                Some(p) => {
                    if p.degree() == Some(1) {
                        let alpha = p.coefficient(0).neg();
                        match r.evaluate(alpha) {
                            None => Ok(PlaceValue::Pole),
                            Some(val) => Ok(PlaceValue::Finite(rf.from_base(val)?)),
                        }
                    } else {
                        let Some(v) = r.prime_valuation(p)? else {
                            return Ok(PlaceValue::Finite(rf.zero()));
                        };
                        if v < 0 {
                            return Ok(PlaceValue::Pole);
                        }
                        if v > 0 {
                            return Ok(PlaceValue::Finite(rf.zero()));
                        }
                        let num_r = rf.from_polynomial(r.numerator())?;
                        let den_r = rf.from_polynomial(r.denominator())?;
                        Ok(PlaceValue::Finite(num_r.div(&den_r)?))
                    }
                }
            },
            (
                FieldRep::Simple(s),
                FunctionVal::Simple(a),
                PlaceBranch::Simple {
                    is_infinite,
                    prime_data,
                    ..
                },
            ) => {
                let (w_num, w_den) = simple_to_order_omega(s, a, *is_infinite)?;
                let order = if *is_infinite {
                    &s.infinite_order
                } else {
                    &s.finite_order
                };
                match order.evaluate_omega_at_prime(prime_data, &w_num, &w_den)? {
                    None => Ok(PlaceValue::Pole),
                    Some(poly) => Ok(PlaceValue::Finite(rf.from_polynomial(&poly)?)),
                }
            }
            (FieldRep::Tower(t), FunctionVal::Tower(a), PlaceBranch::Tower { .. }) => {
                let (_plan, batch) =
                    eval_tower_elems_at_place(&t.steps, place, core::slice::from_ref(a), 2)?;
                let ser = &batch[0];
                match ser.valuation() {
                    Some(v) if v < 0 => Ok(PlaceValue::Pole),
                    Some(0) => Ok(PlaceValue::Finite(rf.from_polynomial(&ser.coeff(0))?)),
                    _ => Ok(PlaceValue::Finite(rf.zero())),
                }
            }
            _ => unreachable!("place matches owning field"),
        }
    }

    /// Evaluate this function at a checked degree-1 [`RationalPlace`],
    /// returning `PlaceValue<Elem<F>>`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on algebra or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn evaluate_rational(
        &self,
        place: &RationalPlace<F>,
    ) -> Result<PlaceValue<Elem<F>>, Error> {
        assert_same_field(
            "Function::evaluate_rational",
            self.field_token(),
            place.as_place().field_token(),
        );
        // Fast path for unramified rational places of RationalField and SimpleExtension.
        if let (
            FieldRep::Simple(s),
            FunctionVal::Simple(a),
            PlaceBranch::Simple {
                newton_anchor: Some((alpha, y_tilde_beta)),
                ..
            },
        ) = (&self.field.rep, &self.val, &place.as_place().inner.branch)
        {
            let cn_a = s.leading_y_coeff.evaluate(*alpha);
            if !cn_a.is_zero() {
                let y_val = y_tilde_beta.mul(cn_a.inv());
                let mut acc = Elem::<F>::ZERO;
                let mut y_pow = Elem::<F>::ONE;
                let mut all_regular = true;
                for rj in a.coefficients() {
                    if !rj.is_zero() {
                        if let Some(v) = rj.evaluate(*alpha) {
                            acc = acc.add(v.mul(y_pow));
                        } else {
                            all_regular = false;
                            break;
                        }
                    }
                    y_pow = y_pow.mul(y_val);
                }
                if all_regular {
                    return Ok(PlaceValue::Finite(acc));
                }
            }
        }
        Ok(self
            .evaluate(place.as_place())?
            .map(|res| res.as_base().expect("degree-1 residue lies in base field")))
    }

    /// Expand this function as a truncated [`LaurentJet`] up to `O(t_P^cutoff)`
    /// into reusable `out` using `workspace`.
    ///
    /// On warmed unramified rational places with canonical local parameters,
    /// executes with zero steady-state heap allocations (`A4`).
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on precision limits or algebra failure.
    ///
    /// # Panics
    ///
    /// Panics if `param` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn expand_into(
        &self,
        param: &LocalParameter<F>,
        cutoff: i64,
        workspace: &mut ExpansionWorkspace<F>,
        out: &mut LaurentJet<F>,
    ) -> Result<(), Error> {
        assert_same_field(
            "Function::expand_into",
            self.field_token(),
            param.field_token(),
        );
        if self.is_zero() {
            out.assign_from_packed(param, cutoff, cutoff, &[])?;
            return Ok(());
        }

        // Fast zero-allocation warmed rational Newton path for canonical
        // unramified rational places on RationalField and SimpleExtension!
        if param.is_canonical()
            && self.try_expand_zero_alloc_newton(param, cutoff, workspace, out)?
        {
            return Ok(());
        }

        // General exact path (ramified, infinite, custom parameter, or tower).
        let (start, coeffs_vec) = self.expand_rational_general(param, cutoff)?;
        let span = coeffs_vec.len();
        workspace.ensure_scratch(span.max(1), 1)?;
        let byte_len = checked_mul(span, F::BYTES, "packed jet bytes")?;
        for (idx, &elem) in coeffs_vec.iter().enumerate() {
            F::encode(
                &mut workspace.packed_out[idx * F::BYTES..(idx + 1) * F::BYTES],
                elem,
            );
        }
        out.assign_from_packed(param, start, cutoff, &workspace.packed_out[..byte_len])?;
        Ok(())
    }

    /// Expand this function over the explicit half-open window `[start, cutoff)`
    /// directly into caller slice `out` (length `(cutoff - start) as usize`),
    /// proving zero allocations on warmed rational Newton places (`A4`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `self` has a pole strictly
    /// below `start`.
    ///
    /// # Panics
    ///
    /// Panics if `param` belongs to a different field, `cutoff < start`, or
    /// `out.len() != (cutoff - start) as usize` (`E3`).
    #[track_caller]
    pub fn expand_window_into(
        &self,
        param: &LocalParameter<F>,
        start: i64,
        cutoff: i64,
        workspace: &mut ExpansionWorkspace<F>,
        out: &mut [Elem<F>],
    ) -> Result<(), Error> {
        assert_same_field(
            "Function::expand_window_into",
            self.field_token(),
            param.field_token(),
        );
        assert!(
            cutoff >= start,
            "Function::expand_window_into: malformed precision interval cutoff ({cutoff}) < start ({start})"
        );
        let span = usize::try_from(cutoff - start).expect("nonnegative window");
        assert_eq!(
            out.len(),
            span,
            "Function::expand_window_into: output slice length ({}) != window span ({span})",
            out.len()
        );
        out.fill(Elem::<F>::ZERO);
        if span == 0 || self.is_zero() {
            return Ok(());
        }

        // Zero-alloc Newton fast path writing directly into `out`!
        if param.is_canonical()
            && self.try_expand_window_zero_alloc(param, start, cutoff, workspace, out)?
        {
            return Ok(());
        }

        let (gen_start, coeffs) = self.expand_rational_general(param, cutoff)?;
        // Check no nonzero term below `start`.
        for (k, &c) in coeffs.iter().enumerate() {
            let exp = checked_add_i64(gen_start, i64::try_from(k).unwrap_or(0), "window exp")?;
            if exp < start {
                if !c.is_zero() {
                    return Err(Error::InvalidCurveParameters {
                        reason: "function has pole order exceeding requested window start",
                    });
                }
            } else if exp < cutoff {
                let dst = usize::try_from(exp - start).expect("exp >= start");
                out[dst] = c;
            }
        }
        Ok(())
    }

    /// Convenience allocating Laurent expansion up to `O(t_P^cutoff)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on resource or algebra failure.
    ///
    /// # Panics
    ///
    /// Panics if `param` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn expand(&self, param: &LocalParameter<F>, cutoff: i64) -> Result<LaurentJet<F>, Error> {
        let mut ws = ExpansionWorkspace::new();
        let mut out = LaurentJet::zero(param.clone(), cutoff, cutoff);
        self.expand_into(param, cutoff, &mut ws, &mut out)?;
        Ok(out)
    }

    /// Shared zero-allocation Newton series core for finite rational places of
    /// `RationalField` and unramified finite rational places of `SimpleExtension`.
    ///
    /// On success, populates `workspace.out_buf[..span]` with coefficients for
    /// exponents `start..cutoff` and returns `Ok(Some((start, span)))`.
    #[allow(clippy::too_many_lines)]
    fn try_fill_newton_out_buf(
        &self,
        param: &LocalParameter<F>,
        cutoff: i64,
        workspace: &mut ExpansionWorkspace<F>,
    ) -> Result<Option<(i64, usize)>, Error> {
        let place = param.place().as_place();
        let (rfs, alpha, y_anchor): (&[RationalFunction<F>], Elem<F>, Option<Elem<F>>) =
            match (&self.field.rep, &self.val, &place.inner.branch) {
                (
                    FieldRep::Rational(_),
                    FunctionVal::Rational(r),
                    PlaceBranch::Rational {
                        base_prime: Some(p),
                    },
                ) if p.degree() == Some(1) => {
                    (core::slice::from_ref(r), p.coefficient(0).neg(), None)
                }
                (
                    FieldRep::Simple(_),
                    FunctionVal::Simple(s),
                    PlaceBranch::Simple {
                        newton_anchor: Some((alpha, beta)),
                        ..
                    },
                ) => (s.coefficients(), *alpha, Some(*beta)),
                _ => return Ok(None),
            };

        let mut max_poly_c = 1_usize;
        let mut max_den_deg = 0_usize;
        for rf in rfs {
            max_poly_c = max_poly_c
                .max(rf.numerator().coefficient_count())
                .max(rf.denominator().coefficient_count());
            if let Some(d) = rf.denominator().degree() {
                max_den_deg = max_den_deg.max(d);
            }
        }

        // Pass 1 requires `max_den_deg + 1` coefficients so `den(alpha + T)`
        // never misses its leading `T^{max_den_deg}` term (e.g., `(x - alpha)^d`
        // when `cutoff <= 0`). Pass 2 requires `vd + eff_len = 2 * vd + cutoff <=
        // 2 * max_den_deg + cutoff` coefficients for series inversion.
        let min_den_prec = max_den_deg.checked_add(1).ok_or(Error::GeometryOverflow {
            resource: "newton denominator scan precision",
        })?;
        let two_den = checked_mul(2, max_den_deg, "newton series inversion precision")?;
        let inv_prec = i128::try_from(two_den)
            .ok()
            .and_then(|v| v.checked_add(i128::from(cutoff)))
            .and_then(|v| {
                if v <= 0 {
                    Some(0_usize)
                } else {
                    usize::try_from(v).ok()
                }
            })
            .ok_or(Error::GeometryOverflow {
                resource: "newton expansion precision",
            })?;
        let work_prec = min_den_prec.max(inv_prec).max(1);

        match (&self.field.rep, y_anchor) {
            (FieldRep::Rational(_), None) => {
                workspace.ensure_rational_jet_cache(
                    self.field_token(),
                    place.key(),
                    alpha,
                    work_prec,
                    max_poly_c,
                )?;
            }
            (FieldRep::Simple(s), Some(beta)) => {
                workspace.ensure_simple_newton_cache(
                    self.field_token(),
                    place.key(),
                    alpha,
                    beta,
                    &s.monic_eq,
                    &s.leading_y_coeff,
                    work_prec,
                    max_poly_c,
                )?;
            }
            _ => return Ok(None),
        }

        let Some(cache) = workspace.newton_cache.as_mut() else {
            return Ok(None);
        };
        let cache_prec = cache.precision;

        // Pass 1: find maximum denominator valuation `max_vd` across rfs (zero alloc!).
        let mut max_vd = 0_usize;
        for rf in rfs {
            if rf.is_zero() || rf.is_polynomial() {
                continue;
            }
            let d = rf.denominator();
            let len_d = d.coefficient_count();
            for (k, slot) in workspace.poly_buf.iter_mut().take(len_d).enumerate() {
                *slot = d.coefficient(k);
            }
            workspace.den_buf[..cache_prec].fill(Elem::<F>::ZERO);
            cache.jet_plan.evaluate_into(
                &workspace.poly_buf[..len_d],
                &mut cache.jet_scratch,
                &mut workspace.den_buf[..cache_prec],
            );
            let vd = workspace.den_buf[..cache_prec]
                .iter()
                .position(|c| !c.is_zero())
                .unwrap_or(0);
            if vd > max_vd {
                max_vd = vd;
            }
        }

        let start = -to_i64_checked(max_vd, "jet start exponent")?;
        if cutoff <= start {
            return Ok(Some((cutoff, 0)));
        }
        let span = to_usize_checked(cutoff - start, "jet span")?;
        if span > cache_prec {
            return Ok(None);
        }

        workspace.out_buf[..span].fill(Elem::<F>::ZERO);

        // Pass 2: accumulate each term r_j(alpha + T) * y^j(alpha + T) shifted by max_vd.
        for (j, rf) in rfs.iter().enumerate() {
            if rf.is_zero() {
                continue;
            }
            let num = rf.numerator();
            let len_n = num.coefficient_count();
            for (k, slot) in workspace.poly_buf.iter_mut().take(len_n).enumerate() {
                *slot = num.coefficient(k);
            }
            workspace.trans_buf[..cache_prec].fill(Elem::<F>::ZERO);
            cache.jet_plan.evaluate_into(
                &workspace.poly_buf[..len_n],
                &mut cache.jet_scratch,
                &mut workspace.trans_buf[..cache_prec],
            );

            if rf.is_polynomial() {
                workspace.num_buf[..span].fill(Elem::<F>::ZERO);
                if max_vd < span {
                    let copy_len = span - max_vd;
                    workspace.num_buf[max_vd..span]
                        .copy_from_slice(&workspace.trans_buf[..copy_len]);
                }
            } else {
                let den = rf.denominator();
                let len_d = den.coefficient_count();
                for (k, slot) in workspace.poly_buf.iter_mut().take(len_d).enumerate() {
                    *slot = den.coefficient(k);
                }
                workspace.den_buf[..cache_prec].fill(Elem::<F>::ZERO);
                cache.jet_plan.evaluate_into(
                    &workspace.poly_buf[..len_d],
                    &mut cache.jet_scratch,
                    &mut workspace.den_buf[..cache_prec],
                );
                let vd = workspace.den_buf[..cache_prec]
                    .iter()
                    .position(|c| !c.is_zero())
                    .unwrap_or(0);
                let shift = max_vd - vd;
                if shift >= span {
                    continue;
                }
                let eff_len = span - shift;
                if vd + eff_len > cache_prec {
                    return Ok(None);
                }
                invert_series_in_place(&workspace.den_buf[vd..], &mut workspace.inv_buf, eff_len);
                workspace.num_buf[..shift].fill(Elem::<F>::ZERO);
                mul_series_in_place(
                    &workspace.trans_buf,
                    &workspace.inv_buf,
                    &mut workspace.num_buf[shift..span],
                    eff_len,
                );
            }

            mac_series_in_place(
                &workspace.num_buf,
                &cache.y_powers[j],
                &mut workspace.out_buf,
                span,
            );
        }

        Ok(Some((start, span)))
    }

    fn try_expand_zero_alloc_newton(
        &self,
        param: &LocalParameter<F>,
        cutoff: i64,
        workspace: &mut ExpansionWorkspace<F>,
        out: &mut LaurentJet<F>,
    ) -> Result<bool, Error> {
        let Some((start, span)) = self.try_fill_newton_out_buf(param, cutoff, workspace)? else {
            return Ok(false);
        };
        if span == 0 {
            out.assign_from_packed(param, cutoff, cutoff, &[])?;
            return Ok(true);
        }
        let byte_len = span * F::BYTES;
        for (idx, &elem) in workspace.out_buf[..span].iter().enumerate() {
            F::encode(
                &mut workspace.packed_out[idx * F::BYTES..(idx + 1) * F::BYTES],
                elem,
            );
        }
        out.assign_from_packed(param, start, cutoff, &workspace.packed_out[..byte_len])?;
        Ok(true)
    }

    fn try_expand_window_zero_alloc(
        &self,
        param: &LocalParameter<F>,
        start: i64,
        cutoff: i64,
        workspace: &mut ExpansionWorkspace<F>,
        out: &mut [Elem<F>],
    ) -> Result<bool, Error> {
        let Some((gen_start, gen_span)) = self.try_fill_newton_out_buf(param, cutoff, workspace)?
        else {
            return Ok(false);
        };
        for (k, &c) in workspace.out_buf[..gen_span].iter().enumerate() {
            let exp = gen_start + i64::try_from(k).unwrap_or(0);
            if exp < start {
                if !c.is_zero() {
                    return Err(Error::InvalidCurveParameters {
                        reason: "function has pole order exceeding requested window start",
                    });
                }
            } else if exp < cutoff {
                out[usize::try_from(exp - start).unwrap_or(0)] = c;
            }
        }
        Ok(true)
    }

    /// General exact expansion at any rational place (including ramified,
    /// infinite, tower, and custom uniformizers).
    fn expand_rational_general(
        &self,
        param: &LocalParameter<F>,
        cutoff: i64,
    ) -> Result<(i64, Vec<Elem<F>>), Error> {
        let place = param.place().as_place();
        if param.is_canonical() {
            let (_plan, ser) = self.expand_ext_laurent(place, cutoff)?;
            if ser.is_zero_to_cutoff() {
                return Ok((cutoff, Vec::new()));
            }
            let start = ser.val;
            let span = to_usize_checked(cutoff - start, "general expansion span")?;
            let mut out = vec![Elem::<F>::ZERO; span];
            for (k, slot) in out.iter_mut().enumerate().take(ser.term_count()) {
                *slot = ser.coeff_elem_at_idx(k, 0);
            }
            return Ok((start, out));
        }

        // Custom uniformizer u = u(t_can) with v_P(u) == 1:
        // Expand both `self` and `u` in canonical t_can, revert u(t_can) to
        // t_can(u), and compose self(t_can(u))!
        let ff = self.field();
        let u_ambient = param
            .inner
            .custom_uniformizer
            .as_ref()
            .expect("custom parameter stores uniformizer")
            .clone();
        let u_fn = Self::from_ambient_vec(&ff, u_ambient)?;
        let v_self = match self.valuation(place)? {
            Valuation::Infinity => return Ok((cutoff, Vec::new())),
            Valuation::Finite(v) => v,
        };
        if v_self >= cutoff {
            return Ok((cutoff, Vec::new()));
        }
        let span_needed = usize::try_from(cutoff - v_self).unwrap_or(1) + 4;
        let u_cutoff = i64::try_from(span_needed + 2).unwrap_or(8);
        let (plan, f_can) = self.expand_ext_laurent(place, cutoff)?;
        let (_, u_can) = u_fn.expand_ext_laurent(place, u_cutoff)?;
        let t_of_u = revert_unit_series(&u_can, span_needed + 1, &plan)?;
        let composed = compose_series(&f_can, &t_of_u, cutoff, &plan)?;
        if composed.is_zero_to_cutoff() {
            return Ok((cutoff, Vec::new()));
        }
        let start = composed.val;
        let span = to_usize_checked(cutoff - start, "custom param expansion span")?;
        let mut out = vec![Elem::<F>::ZERO; span];
        for (k, slot) in out.iter_mut().enumerate().take(composed.term_count()) {
            *slot = composed.coeff_elem_at_idx(k, 0);
        }
        Ok((start, out))
    }

    /// Exact local Laurent expansion in `kappa(P)((t_P))` at ANY closed place
    /// `place` (degree 1 or higher degree `d > 1`, finite or infinite, tame or
    /// wild) using canonical uniformizer `t_P` and Frobenius-fixed Teichmüller
    /// lifts for higher-degree places.
    pub(crate) fn expand_ext_laurent(
        &self,
        place: &Place<F>,
        cutoff: i64,
    ) -> Result<(ModulusPlan<F>, ExtLaurent<F>), Error> {
        let plan = new_modulus_plan(
            place.residue_field().modulus(),
            "invalid residue field modulus",
        )?;
        let res_deg = plan.modulus().degree().unwrap_or(1);
        if self.is_zero() {
            return Ok((plan, ExtLaurent::zero(cutoff, res_deg)));
        }

        match (&self.field.rep, &self.val, &place.inner.branch) {
            (
                FieldRep::Rational(_),
                FunctionVal::Rational(r),
                PlaceBranch::Rational { base_prime },
            ) => {
                let v0 = match self.valuation(place)? {
                    Valuation::Infinity => return Ok((plan, ExtLaurent::zero(cutoff, res_deg))),
                    Valuation::Finite(v) => v,
                };
                if v0 >= cutoff {
                    return Ok((plan, ExtLaurent::zero(cutoff, res_deg)));
                }
                let span = usize::try_from(cutoff - v0).unwrap_or(1) + 4;
                let x_ser = match base_prime {
                    None => ExtLaurent::t_power(-1, i64::try_from(span + 4).unwrap_or(8), res_deg),
                    Some(p) if p.degree() == Some(1) => {
                        let alpha = p.coefficient(0).neg();
                        ExtLaurent::from_shifted(
                            0,
                            i64::try_from(span + 4).unwrap_or(8),
                            &[Polynomial::constant(alpha)?, Polynomial::one()?],
                            &plan,
                        )?
                    }
                    Some(p) => {
                        // In Fq[T]/(p(T)), T is a root of p(x) = t!
                        let theta =
                            Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
                        lift_base_prime_series(p, &theta, span + 4, &plan)?
                    }
                };
                let val_ser = x_ser
                    .eval_base_rational_at_locus(r, base_prime.as_ref(), &plan)?
                    .truncate(cutoff);
                Ok((plan, val_ser))
            }
            (
                FieldRep::Simple(s),
                FunctionVal::Simple(a),
                PlaceBranch::Simple {
                    is_infinite,
                    prime_data,
                    ..
                },
            ) => {
                let v0 = match self.valuation(place)? {
                    Valuation::Infinity => return Ok((plan, ExtLaurent::zero(cutoff, res_deg))),
                    Valuation::Finite(v) => v,
                };
                if v0 >= cutoff {
                    return Ok((plan, ExtLaurent::zero(cutoff, res_deg)));
                }
                let span = to_usize_checked(cutoff - v0, "simple expansion span")?;
                let order = if *is_infinite {
                    &s.infinite_order
                } else {
                    &s.finite_order
                };
                let (w_num, w_den) = simple_to_order_omega(s, a, *is_infinite)?;
                let coeffs =
                    peel_simple_laurent_series(order, prime_data, &w_num, &w_den, v0, span, &plan)?;
                let ser = ExtLaurent::from_shifted(v0, cutoff, &coeffs, &plan)?;
                Ok((plan, ser))
            }
            (FieldRep::Tower(t), FunctionVal::Tower(a), PlaceBranch::Tower { .. }) => {
                let v0 = match self.valuation(place)? {
                    Valuation::Infinity => return Ok((plan, ExtLaurent::zero(cutoff, res_deg))),
                    Valuation::Finite(v) => v,
                };
                if v0 >= cutoff {
                    return Ok((plan, ExtLaurent::zero(cutoff, res_deg)));
                }
                let (t_plan, batch) = eval_tower_elems_at_place(
                    &t.steps,
                    place,
                    core::slice::from_ref(a),
                    cutoff + 2,
                )?;
                let ser = batch[0].truncate(cutoff);
                Ok((t_plan, ser))
            }
            _ => unreachable!("place matches owning field"),
        }
    }

    /// Exact principal divisor `(self) = sum_P v_P(self) * P` of degree `0`.
    ///
    /// Uses norm factorization on integral numerators and denominators (immune
    /// to zero-pole cancellation inside fibres) so it works without enumerating
    /// all places even over large prime fields (`Mersenne31`, `Goldilocks`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ZeroPrincipalDivisor`] when `self` is zero.
    pub fn principal_divisor(&self, limits: Limits) -> Result<Divisor<F>, Error> {
        if self.is_zero() {
            return Err(Error::ZeroPrincipalDivisor);
        }
        let ff = self.field();
        let mut terms: Vec<(Place<F>, i64)> = Vec::new();

        // Infinite places always checked directly.
        for inf_p in ff.infinite_places() {
            if let Valuation::Finite(v) = self.valuation(inf_p)?
                && v != 0
            {
                terms.push((inf_p.clone(), v));
            }
        }

        // Collect all candidate finite base primes without allowing zero-pole
        // cancellation inside a fibre!
        let candidate_primes = self.candidate_finite_divisor_primes()?;
        for prime in &candidate_primes {
            let fibre = ff.places_over_validated(prime, limits)?;
            for pl in fibre {
                if let Valuation::Finite(v) = self.valuation(&pl)?
                    && v != 0
                {
                    terms.push((pl, v));
                }
            }
        }

        Divisor::from_terms(&ff, terms)
    }

    /// Collect a finite superset of monic irreducible `p(x) in Fq[x]` above
    /// which `self` (assumed nonzero) can have a finite zero or pole.
    fn candidate_finite_divisor_primes(&self) -> Result<Vec<Polynomial<F>>, Error> {
        let mut primes: Vec<Polynomial<F>> = Vec::new();

        match (&self.field.rep, &self.val) {
            (FieldRep::Rational(_), FunctionVal::Rational(r)) => {
                push_irreducible_factors(r.numerator(), &mut primes)?;
                push_irreducible_factors(r.denominator(), &mut primes)?;
            }
            (FieldRep::Simple(s), FunctionVal::Simple(a)) => {
                // Write self = u / d(x) with u in O_K (finite_order) and d(x) in Fq[x].
                // Every finite pole lies above a factor of d(x); every finite zero lies
                // above a factor of N_{K/Fq(x)}(u) = det(M_u) in Fq[x] (no cancellation!).
                let (ay, ad) = a.to_internal_y(&s.leading_y_coeff)?;
                let (u_omega, d_poly) = s.finite_order.y_to_omega(&ay, &ad)?;
                push_irreducible_factors(&d_poly, &mut primes)?;
                let norm_u = order_element_norm(&s.finite_order, &u_omega)?;
                push_irreducible_factors(&norm_u, &mut primes)?;
            }
            (FieldRep::Tower(t), FunctionVal::Tower(a)) => {
                // Include all ramified primes, all denominators of `a`, and all
                // numerator/denominator factors of the recursive tower norm!
                for p in &t.ramified_base_primes {
                    if !primes.contains(p) {
                        primes.push(p.clone());
                    }
                }
                let mut lcm_den = Polynomial::one()?;
                for (_, rf) in a.terms() {
                    lcm_den = crate::hess::poly_lcm(&lcm_den, rf.denominator())?;
                }
                push_irreducible_factors(&lcm_den, &mut primes)?;
                // Scale a by lcm_den so its coefficients are polynomials in x_0, then
                // compute its recursive norm down to Fq(x_0)!
                let scale_rf = RationalFunction::from_polynomial(lcm_den)?;
                let scale_elem = TowerElement::from_rational(t.level, scale_rf)?;
                let cleared = tower_mul(&t.steps, t.level, a, &scale_elem)?;
                let norm_rf = tower_element_norm(&t.steps, t.level, &cleared)?;
                push_irreducible_factors(norm_rf.numerator(), &mut primes)?;
                push_irreducible_factors(norm_rf.denominator(), &mut primes)?;
            }
            _ => unreachable!("representation matches field"),
        }
        Ok(primes)
    }
}

fn push_irreducible_factors<F: FieldBuffer>(
    poly: &Polynomial<F>,
    primes: &mut Vec<Polynomial<F>>,
) -> Result<(), Error> {
    if poly.degree().is_none_or(|d| d == 0) {
        return Ok(());
    }
    let facs = factor_checked(poly, "principal divisor norm factorization")?;
    for f in facs {
        if !primes.contains(&f.factor) {
            primes.push(f.factor);
        }
    }
    Ok(())
}

/// Convert a user `SimpleElement` to `(w_num, w_den)` in either `finite_order`
/// (`is_infinite == false`) or `infinite_order` (`is_infinite == true`).
pub(crate) fn simple_to_order_omega<F: FieldBuffer>(
    data: &SimpleFieldData<F>,
    elem: &SimpleElement<F>,
    is_infinite: bool,
) -> Result<(Vec<Polynomial<F>>, Polynomial<F>), Error> {
    let (y_num, y_den) = elem.to_internal_y(&data.leading_y_coeff)?;
    if !is_infinite {
        return data.finite_order.y_to_omega(&y_num, &y_den);
    }
    let deg = data.monic_eq.degree;
    let mut max_shift = y_den.degree().unwrap_or(0);
    for (j, poly) in y_num.iter().enumerate() {
        if let Some(d) = poly.degree() {
            max_shift = max_shift.max(d + j * data.k_inf);
        }
    }
    let flip = |poly: &Polynomial<F>, shift: usize| -> Result<Polynomial<F>, Error> {
        let Some(poly_deg) = poly.degree() else {
            return Ok(Polynomial::zero());
        };
        let mut coeffs = vec![Elem::<F>::ZERO; shift + 1];
        for idx in 0..=poly_deg {
            let coeff = poly.coefficient(idx);
            if !coeff.is_zero() {
                coeffs[shift - idx] = coeff;
            }
        }
        Ok(Polynomial::from_coefficients(&coeffs)?)
    };
    let z_den = flip(&y_den, max_shift)?;
    let mut z_num = try_reserve_vec(deg, "finite to infinite Z num")?;
    for (j, poly) in y_num.iter().enumerate() {
        if poly.is_zero() {
            z_num.push(Polynomial::zero());
        } else {
            z_num.push(flip(poly, max_shift - j * data.k_inf)?);
        }
    }
    data.infinite_order.y_to_omega(&z_num, &z_den)
}

/// Invert `y_num / y_den` in `Fq(x)[Y] / (f_tilde)` via `n x n` Bareiss
/// polynomial matrix inversion on the multiplication matrix `M_{y_num}`.
fn invert_in_simple_eq<F: FieldBuffer>(
    eq: &crate::order::MonicEquation<F>,
    y_num: &[Polynomial<F>],
    y_den: &Polynomial<F>,
) -> Result<(Vec<Polynomial<F>>, Polynomial<F>), Error> {
    let n = eq.degree;
    // Build n x n matrix whose row i is Y^i * y_num mod f_tilde.
    let mut entries = try_reserve_vec(checked_mul(n, n, "simple inv matrix")?, "simple inv")?;
    let mut ei = vec![Polynomial::zero(); n];
    for i in 0..n {
        ei[i] = Polynomial::one()?;
        let prod = eq.mul_elements(&ei, y_num)?;
        ei[i] = Polynomial::zero();
        for p in prod {
            entries.push(p);
        }
    }
    let mat = PolynomialMatrix::from_entries(n, n, entries)?;
    let (delta, adj) =
        crate::order::invert_poly_matrix_bareiss(&mat)?.ok_or(Error::DivisionByZero)?;
    // Row 0 of adj satisfies (row_0(adj) * M_{y_num}) = delta * e_0 => (row_0(adj) / delta) * y_num = 1!
    // Multiply by y_den to invert (y_num / y_den).
    let mut inv_num = try_reserve_vec(n, "simple inverse numerator")?;
    for j in 0..n {
        let e = adj.entry(0, j).cloned().unwrap_or_else(Polynomial::zero);
        inv_num.push(e.multiply(y_den)?);
    }
    reduce_poly_vec_fraction(inv_num, delta)
}

/// Exact field norm `N_{K/Fq(x)}(u) = det(M_u) in Fq[x]` for `u in O_K`.
fn order_element_norm<F: FieldBuffer>(
    order: &Order<F>,
    u_omega: &[Polynomial<F>],
) -> Result<Polynomial<F>, Error> {
    let n = order.degree();
    let mut entries = try_reserve_vec(checked_mul(n, n, "norm matrix")?, "norm matrix")?;
    let mut ei = vec![Polynomial::zero(); n];
    for i in 0..n {
        ei[i] = Polynomial::one()?;
        let prod = order.mul_omega(&ei, u_omega)?;
        ei[i] = Polynomial::zero();
        for p in prod {
            entries.push(p);
        }
    }
    let mat = PolynomialMatrix::from_entries(n, n, entries)?;
    Ok(mat.determinant()?)
}

/// Recursive tower field norm `N_{K_level / Fq(x_0)}(a)` via step-by-step
/// relative norm determinants `N_{K_l / K_{l-1}}`.
fn tower_element_norm<F: FieldBuffer>(
    steps: &[crate::tower_rr::CompiledTowerStep<F>],
    level: usize,
    a: &TowerElement<F>,
) -> Result<RationalFunction<F>, Error> {
    if level == 0 {
        return Ok(a
            .as_rational()
            .cloned()
            .unwrap_or_else(|| RationalFunction::zero().expect("zero")));
    }
    let n = steps[level - 1].degree;
    let lower = level - 1;
    // Build n x n multiplication matrix of `a` over K_{lower} in basis 1, x_l, ..., x_l^{n-1}.
    let mut mat: Vec<Vec<TowerElement<F>>> = try_reserve_vec(n, "relative norm matrix")?;
    for i in 0..n {
        let mut exp = vec![0_usize; level];
        exp[level - 1] = i;
        let xi = TowerElement::from_terms(level, vec![(exp, RationalFunction::one()?)])?;
        let prod = tower_mul(steps, level, &xi, a)?;
        mat.push(prod.split_top_variable(n)?);
    }
    let det_lower = tower_matrix_det(steps, lower, mat)?;
    tower_element_norm(steps, lower, &det_lower)
}

/// Exact Gaussian determinant of an `n x n` matrix over `K_level`.
fn tower_matrix_det<F: FieldBuffer>(
    steps: &[crate::tower_rr::CompiledTowerStep<F>],
    level: usize,
    mut a: Vec<Vec<TowerElement<F>>>,
) -> Result<TowerElement<F>, Error> {
    let n = a.len();
    let mut det = TowerElement::one(level)?;
    let mut neg = false;
    for k in 0..n {
        let Some(piv) = (k..n).find(|&r| !a[r][k].is_zero()) else {
            return Ok(TowerElement::zero(level));
        };
        if piv != k {
            a.swap(k, piv);
            neg = !neg;
        }
        let piv_val = a[k][k].clone();
        det = tower_mul(steps, level, &det, &piv_val)?;
        let piv_inv = tower_inv(steps, level, &piv_val)?;
        for r in (k + 1)..n {
            if a[r][k].is_zero() {
                continue;
            }
            let factor = tower_mul(steps, level, &a[r][k], &piv_inv)?;
            let row_k = a[k].clone();
            for c in (k + 1)..n {
                if !row_k[c].is_zero() {
                    let term = tower_mul(steps, level, &factor, &row_k[c])?;
                    a[r][c] = a[r][c].add_raw(&term.neg_raw())?;
                }
            }
        }
    }
    Ok(if neg { det.neg_raw() } else { det })
}

/// Exact `t_P`-adic peeling for `SimpleExtension` in `kappa(P)((t_P))`, using a
/// Hensel-lifted Teichmüller generator `theta_N in O` (`h_P(theta_N) == 0 mod P^N`)
/// when `deg(P) > 1` so higher-degree local residues are canonical and exact.
fn peel_simple_laurent_series<F: FieldBuffer>(
    order: &Order<F>,
    prime_data: &PrimeIdealData<F>,
    w_num: &[Polynomial<F>],
    w_den: &Polynomial<F>,
    start: i64,
    span: usize,
    plan: &ModulusPlan<F>,
) -> Result<Vec<Polynomial<F>>, Error> {
    if span == 0 {
        return Ok(Vec::new());
    }
    let n = order.degree();
    let d_res = prime_data.total_degree;

    // For degree > 1, Hensel-lift theta in O with h_P(theta) == 0 mod p^M
    // where M * e_P >= span + 2 so sigma(c) = c(theta) is an exact ring section
    // kappa(P) -> O / P^{span + 2}!
    let teichmuller = if d_res > 1 {
        let m_p = span.div_ceil(prime_data.ramification_index) + 2;
        Some(lift_teichmuller_generator(order, prime_data, m_p)?)
    } else {
        None
    };

    // Invert uniformizer t_P once in O: t_P^{-1} = t_inv_num / t_inv_den.
    let t_omega = &prime_data.uniformizer_omega;
    let one_poly = Polynomial::one()?;
    let (t_inv_num, t_inv_den) = invert_omega_element(order, t_omega, &one_poly)?;

    // Shift z0 = (w_num / w_den) * t_P^{-start} so v_P(z0) >= 0!
    let (mut cur_num, mut cur_den) = (w_num.to_vec(), w_den.clone());
    if start > 0 {
        let (pn, pd) = pow_omega_element(order, &t_inv_num, &t_inv_den, start.unsigned_abs())?;
        cur_num = order.mul_omega(&cur_num, &pn)?;
        cur_den = cur_den.multiply(&pd)?;
        (cur_num, cur_den) = reduce_poly_vec_fraction(cur_num, cur_den)?;
    } else if start < 0 {
        let (pn, pd) = pow_omega_element(order, t_omega, &one_poly, start.unsigned_abs())?;
        cur_num = order.mul_omega(&cur_num, &pn)?;
        cur_den = cur_den.multiply(&pd)?;
        (cur_num, cur_den) = reduce_poly_vec_fraction(cur_num, cur_den)?;
    }

    // Precision modulus p^M in O: keeping cur_num reduced modulo p^M only works
    // safely if cur_den is coprime to p; instead keep exact reduced fractions
    // (or reduce mod p^M after stripping p-factors of cur_den via beta_P!).
    // Actually, for exactness across arbitrary ramification and denominators:
    // keep (cur_num, cur_den) reduced by gcd, AND if we multiply by t_P^{-1}
    // each step, cur_den only accumulates factors of t_inv_den; cancelling gcd
    // every step keeps degrees small for typical spans!
    let mut coeffs = try_reserve_vec(span, "peeled Laurent coeffs")?;
    for step in 0..span {
        let c_j = order
            .evaluate_omega_at_prime(prime_data, &cur_num, &cur_den)?
            .unwrap_or_else(Polynomial::zero);
        let c_j = plan.reduce(&c_j)?;
        coeffs.push(c_j.clone());
        if step + 1 == span {
            break;
        }
        // Subtract sigma(c_j) from cur_num / cur_den:
        if !c_j.is_zero() {
            let lift_c = if let Some(ref theta) = teichmuller {
                eval_poly_at_omega(order, &c_j, theta)?
            } else {
                let sc = c_j.coefficient(0);
                order.one_in_omega.iter().map(|p| p.scaled(sc)).collect()
            };
            for (slot, lc) in cur_num.iter_mut().zip(lift_c.iter()) {
                if !lc.is_zero() {
                    let term = lc.multiply(&cur_den)?;
                    slot.sub_assign(&term)?;
                }
            }
        }
        // Divide by t_P (multiply by t_P^{-1} = t_inv_num / t_inv_den).
        cur_num = order.mul_omega(&cur_num, &t_inv_num)?;
        cur_den = cur_den.multiply(&t_inv_den)?;
        (cur_num, cur_den) = reduce_poly_vec_fraction(cur_num, cur_den)?;
        let _ = n;
    }
    Ok(coeffs)
}

/// Frobenius Teichmüller lift of `theta in O` satisfying
/// `theta^{q^d} == theta (mod p^m_p)` with `theta mod P == T in kappa(P) = Fq[T]/(h_P)`.
///
/// In characteristic `p`, `x -> x^{q^d}` fixes the Teichmüller representative
/// and multiplies `P`-adic precision by `q^d >= 2` every step without any
/// inversion or CRT auxiliary elements.
fn lift_teichmuller_generator<F: FieldBuffer>(
    order: &Order<F>,
    prime_data: &PrimeIdealData<F>,
    m_p: usize,
) -> Result<Vec<Polynomial<F>>, Error> {
    let n = order.degree();
    let p = &prime_data.base_prime;
    let dp = p.degree().expect("prime positive degree");
    let d_res = prime_data.total_degree;
    // Initial lift theta_0 in O/pO mapping to T = [0, 1, 0, ...] under reduction_map.
    let mut rhs = vec![Elem::<F>::ZERO; d_res];
    rhs[1] = Elem::<F>::ONE;
    let sol =
        solve_linear(prime_data.reduction_map.clone(), &rhs)?.ok_or(Error::GeometryOverflow {
            resource: "Teichmuller initial lift",
        })?;
    let mut theta = lift_quotient_vec(&sol, n, dp)?;

    let q_order = <F as fgf::Field>::ORDER;
    let mut cur_m = 1_usize;
    while cur_m < m_p {
        let next_m = cur_m.saturating_mul(2).min(m_p);
        let p_mod = poly_pow(p, next_m)?;
        let mod_plan = new_modulus_plan(&p_mod, "Teichmuller modulus")?;
        for _ in 0..d_res {
            theta = pow_omega_mod(order, &theta, q_order, &mod_plan)?;
        }
        cur_m = next_m;
    }
    Ok(theta)
}

fn eval_poly_at_omega<F: FieldBuffer>(
    order: &Order<F>,
    poly: &Polynomial<F>,
    x: &[Polynomial<F>],
) -> Result<Vec<Polynomial<F>>, Error> {
    let n = order.degree();
    let Some(deg) = poly.degree() else {
        return Ok(vec![Polynomial::zero(); n]);
    };
    let mut acc: Vec<Polynomial<F>> = order
        .one_in_omega
        .iter()
        .map(|p| p.scaled(poly.coefficient(deg)))
        .collect();
    for k in (0..deg).rev() {
        acc = order.mul_omega(&acc, x)?;
        let c = poly.coefficient(k);
        if !c.is_zero() {
            for (slot, o) in acc.iter_mut().zip(order.one_in_omega.iter()) {
                if !o.is_zero() {
                    slot.add_assign(&o.scaled(c))?;
                }
            }
        }
    }
    Ok(acc)
}

fn pow_omega_mod<F: FieldBuffer>(
    order: &Order<F>,
    base: &[Polynomial<F>],
    mut exp: u128,
    mod_plan: &ModulusPlan<F>,
) -> Result<Vec<Polynomial<F>>, Error> {
    let mut acc: Vec<Polynomial<F>> = order
        .one_in_omega
        .iter()
        .map(|p| mod_plan.reduce(p))
        .collect::<Result<_, _>>()?;
    let mut cur: Vec<Polynomial<F>> = base
        .iter()
        .map(|p| mod_plan.reduce(p))
        .collect::<Result<_, _>>()?;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = order.mul_omega(&acc, &cur)?;
            for p in &mut acc {
                *p = mod_plan.reduce(p)?;
            }
        }
        exp >>= 1;
        if exp > 0 {
            cur = order.mul_omega(&cur, &cur)?;
            for p in &mut cur {
                *p = mod_plan.reduce(p)?;
            }
        }
    }
    Ok(acc)
}

fn invert_omega_element<F: FieldBuffer>(
    order: &Order<F>,
    w_num: &[Polynomial<F>],
    w_den: &Polynomial<F>,
) -> Result<(Vec<Polynomial<F>>, Polynomial<F>), Error> {
    let n = order.degree();
    let mut entries = try_reserve_vec(checked_mul(n, n, "omega inv matrix")?, "omega inv")?;
    let mut ei = vec![Polynomial::zero(); n];
    for i in 0..n {
        ei[i] = Polynomial::one()?;
        let prod = order.mul_omega(&ei, w_num)?;
        ei[i] = Polynomial::zero();
        for p in prod {
            entries.push(p);
        }
    }
    let mat = PolynomialMatrix::from_entries(n, n, entries)?;
    let (delta, adj) =
        crate::order::invert_poly_matrix_bareiss(&mat)?.ok_or(Error::DivisionByZero)?;
    // Solve v * M_{w_num} = delta * one_in_omega => v = one_in_omega * adj!
    let mut inv_num = crate::order::row_times_matrix(&order.one_in_omega, &adj)?;
    for p in &mut inv_num {
        *p = p.multiply(w_den)?;
    }
    reduce_poly_vec_fraction(inv_num, delta)
}

fn pow_omega_element<F: FieldBuffer>(
    order: &Order<F>,
    w_num: &[Polynomial<F>],
    w_den: &Polynomial<F>,
    mut exp: u64,
) -> Result<(Vec<Polynomial<F>>, Polynomial<F>), Error> {
    let mut acc_n = order.one_in_omega.clone();
    let mut acc_d = Polynomial::one()?;
    let mut cur_n = w_num.to_vec();
    let mut cur_d = w_den.clone();
    while exp > 0 {
        if exp & 1 == 1 {
            acc_n = order.mul_omega(&acc_n, &cur_n)?;
            acc_d = acc_d.multiply(&cur_d)?;
            (acc_n, acc_d) = reduce_poly_vec_fraction(acc_n, acc_d)?;
        }
        exp >>= 1;
        if exp > 0 {
            cur_n = order.mul_omega(&cur_n, &cur_n)?;
            cur_d = cur_d.multiply(&cur_d)?;
            (cur_n, cur_d) = reduce_poly_vec_fraction(cur_n, cur_d)?;
        }
    }
    Ok((acc_n, acc_d))
}

/// Series reversion: given `u(t) = c_1 t + c_2 t^2 + ...` (`c_1 != 0`),
/// compute `t(u) = c_1^{-1} u + ... + O(u^prec)` such that `u(t(u)) == u mod u^prec`.
fn revert_unit_series<F: FieldBuffer>(
    u: &ExtLaurent<F>,
    prec: usize,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let cutoff = i64::try_from(prec.max(2)).unwrap_or(4);
    let c1 = u.coeff(1);
    let inv_c1 = plan_inv_checked(plan, &c1)?;
    let du = u.formal_derivative(plan)?;
    let res_deg = plan.modulus().degree().unwrap_or(1);
    let u_var = ExtLaurent::t_power(1, cutoff, res_deg);
    let mut t = ExtLaurent::monomial(&inv_c1, 1, cutoff, plan)?;
    let mut cur = 1_usize;
    while cur < prec {
        let u_of_t = compose_series(u, &t, cutoff, plan)?;
        let diff = u_of_t.sub(&u_var, plan)?;
        if diff.is_zero_to_cutoff() {
            break;
        }
        let du_of_t = compose_series(&du, &t, cutoff, plan)?;
        let step = diff.div(&du_of_t, plan)?;
        t = t.sub(&step, plan)?;
        cur = cur.saturating_mul(2);
    }
    Ok(t.truncate(cutoff))
}

fn lift_base_prime_series<F: FieldBuffer>(
    p: &Polynomial<F>,
    theta: &Polynomial<F>,
    prec: usize,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let cutoff = i64::try_from(prec.max(2)).unwrap_or(8);
    let dp = p.formal_derivative()?;
    let res_deg = plan.modulus().degree().unwrap_or(1);
    let t_ser = ExtLaurent::t_power(1, cutoff, res_deg);
    let mut x = ExtLaurent::constant(theta, cutoff, plan)?;
    let mut cur = 1_usize;
    while cur < prec {
        let px = x.eval_base_poly(p, plan)?;
        let dpx = x.eval_base_poly(&dp, plan)?;
        let diff = px.sub(&t_ser, plan)?;
        if diff.is_zero_to_cutoff() {
            break;
        }
        let step = diff.div(&dpx, plan)?;
        x = x.sub(&step, plan)?;
        cur = cur.saturating_mul(2);
    }
    Ok(x.truncate(cutoff))
}
