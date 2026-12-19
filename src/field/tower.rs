//! Non-flattening recursive function-field towers (`TowerStep<F>`,
//! `RecursiveTower<F>`) with exact relative Hurwitz genera and divisor
//! pullback / pushforward.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use fgf::{FieldBuffer, FieldElem};
use poly_ring::poly::{BivariatePolynomial, Polynomial};

use crate::divisor::Divisor;
use crate::error::Error;
use crate::field::unified::{
    FieldInner, FieldRep, FunctionField, RationalFieldData, TowerFieldData,
    build_rational_infinite_place,
};
use crate::function::tower::TowerElement;
use crate::function::{Function, FunctionVal};
use crate::geometry::{characteristic, checked_mul_i64};
use crate::identity::{FieldToken, assert_same_field};
use crate::params::Limits;
use crate::place::Place;
use crate::place::place::PlaceBranch;
use crate::tower_rr::{
    TowerStepSpec, compile_tower_steps, compute_tower_genera, split_tower_fibre,
};

/// One relative step `K_i / K_{i-1}` in a [`RecursiveTower`].
#[derive(Clone, Debug)]
pub struct TowerStep<F: FieldBuffer> {
    pub(crate) spec: TowerStepSpec<F>,
}

impl<F: FieldBuffer> TowerStep<F> {
    /// Construct an Artin–Schreier step `x_i^r + x_i = rhs_num(x_{i-1}) / rhs_den(x_{i-1})`
    /// where `r = p^s` is a power of `char(F)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `r` is not a power of
    /// `char(F)` with `r >= 2`, or if `rhs_den` is zero.
    pub fn artin_schreier(
        r: usize,
        rhs_num: Polynomial<F>,
        rhs_den: Polynomial<F>,
    ) -> Result<Self, Error> {
        let p = characteristic::<F>();
        if r < 2 || !is_power_of(r as u64, p) {
            return Err(Error::InvalidCurveParameters {
                reason: "Artin-Schreier degree must be a power p^s >= 2 of the characteristic",
            });
        }
        if rhs_den.is_zero() {
            return Err(Error::InvalidCurveParameters {
                reason: "Artin-Schreier denominator cannot be zero",
            });
        }
        let is_gs96 = is_gs96_rhs(r, &rhs_num, &rhs_den);
        Ok(Self {
            spec: TowerStepSpec::ArtinSchreier {
                r,
                rhs_num,
                rhs_den,
                is_gs96,
            },
        })
    }

    /// Construct a tame Kummer step `x_i^degree = rhs_num(x_{i-1}) / rhs_den(x_{i-1})`
    /// with `gcd(degree, char(F)) == 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `degree < 2`,
    /// `char(F) | degree`, or `rhs_den` is zero.
    pub fn kummer(
        degree: usize,
        rhs_num: Polynomial<F>,
        rhs_den: Polynomial<F>,
    ) -> Result<Self, Error> {
        let p = characteristic::<F>();
        if degree < 2 {
            return Err(Error::InvalidCurveParameters {
                reason: "Kummer step degree must be >= 2",
            });
        }
        if (degree as u64).is_multiple_of(p) {
            return Err(Error::Inseparable);
        }
        if rhs_den.is_zero() {
            return Err(Error::InvalidCurveParameters {
                reason: "Kummer step denominator cannot be zero",
            });
        }
        Ok(Self {
            spec: TowerStepSpec::Kummer {
                degree,
                rhs_num,
                rhs_den,
            },
        })
    }

    /// Construct a recursive step from a bivariate recurrence
    /// `Phi(x_{i-1}, x_i) = 0` (`X = x_{i-1}`, `Y = x_i`).
    ///
    /// Automatically recognizes Artin–Schreier (`d(x_{i-1}) * (x_i^r + x_i) - n(x_{i-1}) = 0`)
    /// and Kummer (`d(x_{i-1}) * x_i^n - n(x_{i-1}) = 0`) steps.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolynomial`] if `equation` has nonpositive
    /// `Y`-degree.
    #[allow(clippy::needless_pass_by_value)]
    pub fn from_bivariate(equation: BivariatePolynomial<F>) -> Result<Self, Error> {
        let Some(deg) = equation.y_degree() else {
            return Err(Error::InvalidPolynomial {
                reason: "tower step equation cannot be zero",
            });
        };
        if deg < 1 {
            return Err(Error::InvalidPolynomial {
                reason: "tower step equation must have positive Y-degree",
            });
        }
        let cn = equation
            .y_coefficient(deg)
            .cloned()
            .unwrap_or_else(Polynomial::zero);
        if cn.is_zero() {
            return Err(Error::InvalidPolynomial {
                reason: "tower step leading coefficient cannot be zero",
            });
        }
        let c0 = equation
            .y_coefficient(0)
            .cloned()
            .unwrap_or_else(Polynomial::zero);
        let c1 = equation
            .y_coefficient(1)
            .cloned()
            .unwrap_or_else(Polynomial::zero);
        let mid_zero = (2..deg).all(|j| equation.y_coefficient(j).is_none_or(Polynomial::is_zero));

        let p = characteristic::<F>();
        // Detect Artin-Schreier: cn * (Y^r + Y) + c0 = 0 => Y^r + Y = -c0 / cn.
        if deg >= 2 && is_power_of(deg as u64, p) && mid_zero && c1 == cn {
            return Self::artin_schreier(deg, c0.negated(), cn);
        }
        // Detect Kummer: cn * Y^n + c0 = 0 => Y^n = -c0 / cn.
        if deg >= 2 && !(deg as u64).is_multiple_of(p) && mid_zero && c1.is_zero() {
            return Self::kummer(deg, c0.negated(), cn);
        }
        // Fallback: general step at level 1 (only valid when cn is nonzero and
        // applied at level 1 over Fq(x_0)).
        let mut coeffs = Vec::with_capacity(deg);
        for j in 0..deg {
            let cj = equation
                .y_coefficient(j)
                .cloned()
                .unwrap_or_else(Polynomial::zero);
            let rf = crate::function::rational::RationalFunction::new(cj, cn.clone())?;
            coeffs.push(TowerElement::from_rational(0, rf)?);
        }
        Self::from_relative_polynomial(coeffs)
    }

    /// Construct a general monic relative step
    /// `x_i^n + sum_{j=0}^{n-1} monic_coeffs[j] * x_i^j = 0` where each
    /// coefficient lies in `K_{i-1}`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolynomial`] if `monic_coeffs` is empty.
    pub fn from_relative_polynomial(monic_coeffs: Vec<TowerElement<F>>) -> Result<Self, Error> {
        let degree = monic_coeffs.len();
        if degree == 0 {
            return Err(Error::InvalidPolynomial {
                reason: "relative polynomial must have positive degree",
            });
        }
        Ok(Self {
            spec: TowerStepSpec::General {
                degree,
                coeffs: monic_coeffs,
            },
        })
    }

    /// Relative extension degree `[K_i : K_{i-1}]` of this step.
    #[must_use]
    pub const fn degree(&self) -> usize {
        match &self.spec {
            TowerStepSpec::ArtinSchreier { r, .. } => *r,
            TowerStepSpec::Kummer { degree, .. } | TowerStepSpec::General { degree, .. } => *degree,
        }
    }
}

/// A non-flattening recursive function-field tower
/// `K_0 = Fq(x_0) < K_1 < ... < K_m`.
///
/// Elements are represented natively in sparse mixed-radix form without
/// primitive-element flattening, places track per-level relative ramification
/// and different exponents, and Riemann–Roch spaces are evaluated via the
/// relative trace-dual enclosure engine (`plan.md §3.4`).
#[derive(Clone)]
pub struct RecursiveTower<F: FieldBuffer> {
    inner: Arc<FieldInner<F>>,
}

impl<F: FieldBuffer> fmt::Debug for RecursiveTower<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecursiveTower")
            .field("base_field", &F::NAME)
            .field("height", &self.height())
            .field("step_degrees", &self.step_degrees())
            .field("genus", &self.genus())
            .finish()
    }
}

impl<F: FieldBuffer> PartialEq for RecursiveTower<F> {
    fn eq(&self, other: &Self) -> bool {
        self.inner.token.same(&other.inner.token)
    }
}

impl<F: FieldBuffer> Eq for RecursiveTower<F> {}

impl<F: FieldBuffer> RecursiveTower<F> {
    pub(crate) fn from_inner(inner: Arc<FieldInner<F>>) -> Self {
        Self { inner }
    }

    pub(crate) fn data(&self) -> &TowerFieldData<F> {
        match &self.inner.rep {
            FieldRep::Tower(t) => t,
            _ => unreachable!("RecursiveTower always wraps FieldRep::Tower"),
        }
    }

    /// Construct and certify a recursive tower from its relative steps
    /// `K_1/K_0, ..., K_m/K_{m-1}` under `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTower`] if the step chain is empty or fails
    /// Hurwitz / irreducibility certification, or [`Error::ResourceLimit`] if
    /// height, relative degree, or genus exceeds `limits`.
    pub fn new(steps: Vec<TowerStep<F>>, limits: Limits) -> Result<Self, Error> {
        let specs: Vec<TowerStepSpec<F>> = steps.into_iter().map(|s| s.spec).collect();
        let compiled = compile_tower_steps(&specs, limits)?;
        let (genera_by_level, ramified_base_primes) = compute_tower_genera(&compiled, limits)?;
        let height = compiled.len();

        // Build subfield Arc handles for levels 0..height so `level_field`,
        // `pullback_divisor`, and `pushforward_divisor` work with real distinct
        // FieldTokens and zero circular references.
        let mut subfields: Vec<Arc<FieldInner<F>>> = Vec::with_capacity(height);
        let tok0 = FieldToken::new();
        let inf0 = build_rational_infinite_place::<F>(&tok0)?;
        subfields.push(Arc::new(FieldInner {
            token: tok0,
            genus: 0,
            infinite_places: vec![inf0],
            rep: FieldRep::Rational(RationalFieldData {
                _marker: PhantomData,
            }),
        }));

        for lvl in 1..height {
            let tok = FieldToken::new();
            let inf_places = split_tower_fibre(&compiled, lvl, None, &tok, limits)?;
            let inner_l = Arc::new(FieldInner {
                token: tok,
                genus: genera_by_level[lvl],
                infinite_places: inf_places,
                rep: FieldRep::Tower(TowerFieldData {
                    level: lvl,
                    steps: compiled[..lvl].to_vec(),
                    genera_by_level: genera_by_level[..=lvl].to_vec(),
                    ramified_base_primes: ramified_base_primes.clone(),
                    subfields: subfields.clone(),
                }),
            });
            subfields.push(inner_l);
        }

        let top_token = FieldToken::new();
        let top_inf = split_tower_fibre(&compiled, height, None, &top_token, limits)?;
        // Basic irreducibility sanity check: if there is a totally ramified place
        // above infinity or a ramified locus (sum e_P * f_P == deg), genus check
        // already succeeded; verify total degree of infinite fibre matches product.
        let expected_deg = compiled
            .iter()
            .fold(1_usize, |acc, s| acc.saturating_mul(s.degree));
        let inf_deg_sum: usize = top_inf
            .iter()
            .map(|p| p.ramification_index() * p.relative_degree())
            .sum();
        if inf_deg_sum != expected_deg {
            return Err(Error::InvalidTower {
                level: height,
                reason: "infinite fibre degree sum does not match tower extension degree",
            });
        }

        let top_inner = Arc::new(FieldInner {
            token: top_token,
            genus: genera_by_level[height],
            infinite_places: top_inf,
            rep: FieldRep::Tower(TowerFieldData {
                level: height,
                steps: compiled,
                genera_by_level,
                ramified_base_primes,
                subfields,
            }),
        });
        Ok(Self { inner: top_inner })
    }

    /// Tower height `m` (number of relative extensions above `Fq(x_0)`).
    #[must_use]
    pub fn height(&self) -> usize {
        self.data().level
    }

    /// Relative step degrees `[n_1, ..., n_m]`.
    #[must_use]
    pub fn step_degrees(&self) -> Vec<usize> {
        let t = self.data();
        t.steps[..t.level].iter().map(|s| s.degree).collect()
    }

    /// Exact genus `g(K_m)` at the top of the tower.
    #[must_use]
    pub fn genus(&self) -> usize {
        self.inner.genus
    }

    /// Exact genus `g(K_level)` at intermediate level `0 <= level <= height()`.
    ///
    /// # Panics
    ///
    /// Panics if `level > self.height()` (`E3`).
    #[must_use]
    #[track_caller]
    pub fn genus_at_level(&self, level: usize) -> usize {
        let h = self.height();
        assert!(
            level <= h,
            "RecursiveTower::genus_at_level: level {level} exceeds tower height {h}"
        );
        self.data().genera_by_level[level]
    }

    /// Return the subfield handle `K_level` (`0 <= level <= height()`).
    ///
    /// # Panics
    ///
    /// Panics if `level > self.height()` (`E3`).
    #[must_use]
    #[track_caller]
    pub fn level_field(&self, level: usize) -> FunctionField<F> {
        let h = self.height();
        assert!(
            level <= h,
            "RecursiveTower::level_field: level {level} exceeds tower height {h}"
        );
        if level == h {
            self.as_function_field()
        } else {
            FunctionField::from_inner(Arc::clone(&self.data().subfields[level]))
        }
    }

    /// Convert into a [`FunctionField`] sharing the exact same provenance.
    #[must_use]
    pub fn as_function_field(&self) -> FunctionField<F> {
        FunctionField::from_inner(Arc::clone(&self.inner))
    }

    /// Generator `x_level` (`0 <= level <= height()`) as a global [`Function`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `level > self.height()` (`E3`).
    #[track_caller]
    pub fn generator(&self, level: usize) -> Result<Function<F>, Error> {
        let h = self.height();
        assert!(
            level <= h,
            "RecursiveTower::generator: level {level} exceeds tower height {h}"
        );
        let elem = TowerElement::generator(h, level)?;
        Ok(Function::from_parts(
            Arc::clone(&self.inner),
            FunctionVal::Tower(elem),
        ))
    }

    /// Wrap a [`TowerElement`] of matching height as a global [`Function`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolynomial`] if `elem.height() != self.height()`.
    pub fn from_element(&self, elem: TowerElement<F>) -> Result<Function<F>, Error> {
        if elem.height() != self.height() {
            return Err(Error::InvalidPolynomial {
                reason: "TowerElement height does not match tower height",
            });
        }
        Ok(Function::from_parts(
            Arc::clone(&self.inner),
            FunctionVal::Tower(elem),
        ))
    }

    /// Conorm / pullback `Con_{K_m / K_level}(D)` of a divisor `D` from
    /// `self.level_field(from_level)` up to `self`, using only the fibres of
    /// places in `supp(D)` (never enumerating all places).
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on overflow or fibre-splitting limits.
    ///
    /// # Panics
    ///
    /// Panics if `from_level > self.height()` or `divisor` does not belong to
    /// `self.level_field(from_level)` (`E3`).
    #[track_caller]
    pub fn pullback_divisor(
        &self,
        from_level: usize,
        divisor: &Divisor<F>,
        limits: Limits,
    ) -> Result<Divisor<F>, Error> {
        let h = self.height();
        assert!(
            from_level <= h,
            "RecursiveTower::pullback_divisor: level {from_level} exceeds height {h}"
        );
        let src_field = self.level_field(from_level);
        assert_same_field(
            "RecursiveTower::pullback_divisor",
            src_field.field_token(),
            divisor.field_token(),
        );
        if from_level == h {
            return Ok(divisor.clone());
        }
        let t = self.data();
        let mut out_terms: Vec<(Place<F>, i64)> = Vec::new();
        for (q_place, coeff) in divisor.terms() {
            let coeff = *coeff;
            let base_p = q_place.base_prime();
            let top_fibre = split_tower_fibre(&t.steps, h, base_p, &self.inner.token, limits)?;
            for p_top in top_fibre {
                let PlaceBranch::Tower {
                    parent_keys,
                    steps: hist,
                    ..
                } = &p_top.inner.branch
                else {
                    continue;
                };
                if parent_keys.get(from_level) != Some(q_place.key()) {
                    continue;
                }
                let e_rel: usize = hist[from_level..h].iter().map(|s| s.e_rel).product();
                let scaled = checked_mul_i64(
                    coeff,
                    crate::geometry::to_i64_checked(e_rel, "pullback ramification index")?,
                    "divisor pullback",
                )?;
                out_terms.push((p_top, scaled));
            }
        }
        Divisor::from_terms(&self.as_function_field(), out_terms)
    }

    /// Norm / pushforward `N_{K_m / K_level}(D)` of a divisor `D` from `self`
    /// down to `self.level_field(to_level)` using stored `parent_keys` and
    /// relative residue degrees `f(P | Q)` (never enumerating all places).
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on overflow or resource limits.
    ///
    /// # Panics
    ///
    /// Panics if `to_level > self.height()` or `divisor` does not belong to
    /// `self` (`E3`).
    #[track_caller]
    pub fn pushforward_divisor(
        &self,
        to_level: usize,
        divisor: &Divisor<F>,
        limits: Limits,
    ) -> Result<Divisor<F>, Error> {
        let h = self.height();
        assert!(
            to_level <= h,
            "RecursiveTower::pushforward_divisor: level {to_level} exceeds height {h}"
        );
        assert_same_field(
            "RecursiveTower::pushforward_divisor",
            &self.inner.token,
            divisor.field_token(),
        );
        if to_level == h {
            return Ok(divisor.clone());
        }
        let target_field = self.level_field(to_level);
        let t = self.data();
        let mut out_terms: Vec<(Place<F>, i64)> = Vec::new();
        for (p_top, coeff) in divisor.terms() {
            let coeff = *coeff;
            let PlaceBranch::Tower {
                parent_keys,
                steps: hist,
                ..
            } = &p_top.inner.branch
            else {
                continue;
            };
            let target_key = &parent_keys[to_level];
            let f_rel: usize = hist[to_level..h].iter().map(|s| s.f_rel).product();
            let base_p = p_top.base_prime();
            let lower_place = if to_level == 0 {
                match base_p {
                    None => target_field.infinite_places()[0].clone(),
                    Some(p) => target_field.places_over_validated(p, limits)?[0].clone(),
                }
            } else {
                let lower_fibre = split_tower_fibre(
                    &t.steps,
                    to_level,
                    base_p,
                    target_field.field_token(),
                    limits,
                )?;
                lower_fibre
                    .into_iter()
                    .find(|q| q.key() == target_key)
                    .ok_or(Error::InvalidTower {
                        level: to_level,
                        reason: "lying-under place not found in lower fibre",
                    })?
            };
            let scaled = checked_mul_i64(
                coeff,
                crate::geometry::to_i64_checked(f_rel, "pushforward residue degree")?,
                "divisor pushforward",
            )?;
            out_terms.push((lower_place, scaled));
        }
        Divisor::from_terms(&target_field, out_terms)
    }
}

impl<F: FieldBuffer> From<RecursiveTower<F>> for FunctionField<F> {
    fn from(tower: RecursiveTower<F>) -> Self {
        Self::from_inner(tower.inner)
    }
}

fn is_power_of(mut val: u64, base: u64) -> bool {
    if val < 1 || base < 2 {
        return false;
    }
    while val > 1 {
        if !val.is_multiple_of(base) {
            return false;
        }
        val /= base;
    }
    true
}

fn is_gs96_rhs<F: FieldBuffer>(r: usize, num: &Polynomial<F>, den: &Polynomial<F>) -> bool {
    // Check num == x^r and den == x^{r-1} + 1.
    if num.degree() != Some(r) || !num.coefficient(r).is_one() {
        return false;
    }
    for k in 0..r {
        if !num.coefficient(k).is_zero() {
            return false;
        }
    }
    if den.degree() != Some(r - 1)
        || !den.coefficient(r - 1).is_one()
        || !den.coefficient(0).is_one()
    {
        return false;
    }
    for k in 1..(r - 1) {
        if !den.coefficient(k).is_zero() {
            return false;
        }
    }
    true
}
