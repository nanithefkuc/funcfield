//! Wild-exact Weil differentials (`Differential<F>`), differential spaces
//! (`DifferentialSpace<F>`), and geometric simple-pole residue witnesses
//! (`SimplePoleDifferential<F>`).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::divisor::Divisor;
use crate::error::Error;
use crate::field::FunctionField;
use crate::function::Function;
use crate::geometry::try_reserve_vec;
use crate::identity::assert_same_field;
use crate::params::Limits;
use crate::place::{Place, RationalPlace, Residue, Valuation};
use crate::space::{Coordinates, RiemannRochSpace};

/// A meromorphic Weil differential `omega = g * dx` on a function field `K/Fq`.
///
/// Valuations, divisors, and residues use the wild-exact codifferent
/// `W_x = (dx) = Diff(K / Fq(x)) - 2 * (x)_inf` and characteristic-exact local
/// Laurent expansions (including Frobenius-fixed Teichmüller lifts at
/// higher-degree places).
#[derive(Clone, Debug)]
pub struct Differential<F: FieldBuffer> {
    coeff: Function<F>,
}

impl<F: FieldBuffer> PartialEq for Differential<F> {
    fn eq(&self, other: &Self) -> bool {
        self.coeff == other.coeff
    }
}

impl<F: FieldBuffer> Eq for Differential<F> {}

impl<F: FieldBuffer> Differential<F> {
    /// Construct the differential `coeff * dx`.
    #[must_use]
    pub const fn from_function(coeff: Function<F>) -> Self {
        Self { coeff }
    }

    /// Construct the zero differential `0 * dx` on `field`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn zero(field: &FunctionField<F>) -> Result<Self, Error> {
        Ok(Self {
            coeff: field.zero()?,
        })
    }

    /// Coefficient function `g` in `omega = g * dx`.
    #[must_use]
    pub const fn function(&self) -> &Function<F> {
        &self.coeff
    }

    /// Owning [`FunctionField`].
    #[must_use]
    pub fn field(&self) -> FunctionField<F> {
        self.coeff.field()
    }

    /// Whether this differential is identically zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.coeff.is_zero()
    }

    /// Sum `self + rhs`.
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
        Ok(Self {
            coeff: self.coeff.add(&rhs.coeff)?,
        })
    }

    /// Difference `self - rhs`.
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
        Ok(Self {
            coeff: self.coeff.sub(&rhs.coeff)?,
        })
    }

    /// Negate `-self`.
    #[must_use]
    pub fn neg(&self) -> Self {
        Self {
            coeff: self.coeff.neg(),
        }
    }

    /// Scale by a constant `c in Fq`.
    #[must_use]
    pub fn scale(&self, c: Elem<F>) -> Self {
        Self {
            coeff: self.coeff.scale(c),
        }
    }

    /// Multiply this differential by a global function `h`: `(h * g) * dx`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `h` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn mul_function(&self, h: &Function<F>) -> Result<Self, Error> {
        Ok(Self {
            coeff: self.coeff.mul(h)?,
        })
    }

    /// Valuation `v_P(g * dx) = v_P(g) + v_P(dx)` at `place` (wild-exact in
    /// every characteristic).
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on valuation failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn valuation(&self, place: &Place<F>) -> Result<Valuation, Error> {
        assert_same_field(
            "Differential::valuation",
            self.coeff.field_token(),
            place.field_token(),
        );
        let Valuation::Finite(vg) = self.coeff.valuation(place)? else {
            return Ok(Valuation::Infinity);
        };
        let v_dx = dx_valuation_at_place(place)?;
        let total = vg.checked_add(v_dx).ok_or(Error::GeometryOverflow {
            resource: "differential valuation",
        })?;
        Ok(Valuation::Finite(total))
    }

    /// Canonical divisor `(g * dx) = (g) + W_x` of degree `2g - 2`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ZeroPrincipalDivisor`] when `self` is zero.
    pub fn divisor(&self, limits: Limits) -> Result<Divisor<F>, Error> {
        let g_div = self.coeff.principal_divisor(limits)?;
        let w_x = self.field().canonical_divisor()?;
        g_div.add(&w_x)
    }

    /// Canonical local residue `res_P^{loc}(omega) = [t_P^{-1}](g * dx/dt_P) in kappa(P)`.
    ///
    /// Exact in every characteristic (including wild ramification where
    /// `p | e_P`) and for places of any degree `d = [kappa(P) : Fq] >= 1`,
    /// invariant under the choice of uniformizer `t_P`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on algebra or precision failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn residue(&self, place: &Place<F>) -> Result<Residue<F>, Error> {
        assert_same_field(
            "Differential::residue",
            self.coeff.field_token(),
            place.field_token(),
        );
        let rf = place.residue_field();
        if self.coeff.is_zero() {
            return Ok(rf.zero());
        }
        let Valuation::Finite(v_omega) = self.valuation(place)? else {
            return Ok(rf.zero());
        };
        if v_omega >= 0 {
            return Ok(rf.zero());
        }

        let Valuation::Finite(v_g) = self.coeff.valuation(place)? else {
            return Ok(rf.zero());
        };
        let v_dx = dx_valuation_at_place(place)?;

        // Choose exact cutoffs guaranteeing `min(v_g + cutoff(dx/dt), v_dx + cutoff(g)) >= 0`
        // AND capturing the leading term of dx/dt even under wild ramification!
        let cutoff_dx = (-v_g).max(v_dx + 1).max(0);
        let cutoff_x = cutoff_dx.checked_add(1).ok_or(Error::GeometryOverflow {
            resource: "differential x cutoff",
        })?;
        let cutoff_g = (-v_dx).max(v_g + 1).max(0);

        let x_fn = self.field().x()?;
        let (plan, x_ser) = x_fn.expand_ext_laurent(place, cutoff_x)?;
        let dx_dt = x_ser.formal_derivative(&plan)?;
        let (_, g_ser) = self.coeff.expand_ext_laurent(place, cutoff_g)?;
        let prod = g_ser.mul(&dx_dt, &plan)?;
        let res_poly = prod.residue();
        rf.from_polynomial(&res_poly)
    }

    /// Local residue at a checked degree-1 [`RationalPlace`] in `Fq`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on algebra or precision failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn residue_at_rational(&self, place: &RationalPlace<F>) -> Result<Elem<F>, Error> {
        let res = self.residue(place.as_place())?;
        Ok(res
            .as_base()
            .expect("degree-1 local residue lies in base field"))
    }

    /// Traced residue `Res_{P/Fq}(omega) = Tr_{kappa(P)/Fq}(res_P^{loc}(omega)) in Fq`.
    ///
    /// Satisfies Cauchy's Residue Theorem: `sum_P Res_{P/Fq}(omega) == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on algebra or precision failure.
    ///
    /// # Panics
    ///
    /// Panics if `place` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn residue_trace(&self, place: &Place<F>) -> Result<Elem<F>, Error> {
        Ok(self.residue(place)?.trace())
    }
}

/// Finite-dimensional `Fq`-vector space of Weil differentials
/// `Omega(G) = { omega : (omega) >= G } union { 0 } = L(W_x - G) * dx`.
#[derive(Clone)]
pub struct DifferentialSpace<F: FieldBuffer> {
    divisor: Divisor<F>,
    rr_space: RiemannRochSpace<F>,
    basis: Vec<Differential<F>>,
}

impl<F: FieldBuffer> fmt::Debug for DifferentialSpace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DifferentialSpace")
            .field("dimension", &self.basis.len())
            .field("divisor", &self.divisor)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> DifferentialSpace<F> {
    pub(crate) fn compute(
        field: &FunctionField<F>,
        divisor: &Divisor<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let w_x = field.canonical_divisor()?;
        let target = w_x.sub(divisor)?;
        let rr_space = field.riemann_roch_space(&target, limits)?;
        let basis = rr_space
            .basis()
            .iter()
            .cloned()
            .map(Differential::from_function)
            .collect();
        Ok(Self {
            divisor: divisor.clone(),
            rr_space,
            basis,
        })
    }

    /// Owning [`FunctionField`].
    #[must_use]
    pub fn field(&self) -> &FunctionField<F> {
        self.rr_space.field()
    }

    /// Defining divisor `G` of `Omega(G)`.
    #[must_use]
    pub const fn divisor(&self) -> &Divisor<F> {
        &self.divisor
    }

    /// Underlying Riemann–Roch space `L(W_x - G)`.
    #[must_use]
    pub const fn riemann_roch_space(&self) -> &RiemannRochSpace<F> {
        &self.rr_space
    }

    /// Dimension `i(G) = dim_{Fq} Omega(G) = ell(W_x - G)`.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.basis.len()
    }

    /// Canonical basis `[omega_0, ..., omega_{i(G) - 1}]` of `Omega(G)`.
    #[must_use]
    pub fn basis(&self) -> &[Differential<F>] {
        &self.basis
    }

    /// Reconstruct `sum_m coords[m] * omega_m` from coordinates of `riemann_roch_space()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `coords` belongs to a different space (`E3`).
    #[track_caller]
    pub fn reconstruct(&self, coords: &Coordinates<F>) -> Result<Differential<F>, Error> {
        Ok(Differential::from_function(
            self.rr_space.reconstruct(coords)?,
        ))
    }

    /// Express `omega` in the basis of `Omega(G)`, returning `Ok(None)` if
    /// `omega` does not lie in `Omega(G)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on algebra or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `omega` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn coordinates_of(&self, omega: &Differential<F>) -> Result<Option<Coordinates<F>>, Error> {
        self.rr_space.coordinates_of(omega.function())
    }
}

/// Geometric witness bundling a differential `eta`, its canonical divisor
/// `(eta)`, an ordered set of rational places `[P_0, ..., P_{n-1}]` where `eta`
/// has simple poles (`v_{P_i}(eta) == -1`), and the nonzero local residues
/// `[res_{P_i}(eta)]` in `Fq^times`.
///
/// Serves as the geometric foundation for residue-dual constructions without
/// introducing coding-theoretic concepts into `funcfield` (`X5`).
#[derive(Clone, Debug)]
pub struct SimplePoleDifferential<F: FieldBuffer> {
    differential: Differential<F>,
    divisor: Divisor<F>,
    places: Vec<RationalPlace<F>>,
    residues: Vec<Elem<F>>,
}

impl<F: FieldBuffer> SimplePoleDifferential<F> {
    /// Validate and bundle an explicit differential `eta` against `places`,
    /// checking that `places` are distinct, `v_{P_i}(eta) == -1`, and
    /// `res_{P_i}(eta) != 0` at every `P_i`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `places` is empty, contains
    /// duplicates, or any place is not a simple pole of `differential`.
    ///
    /// # Panics
    ///
    /// Panics if any place belongs to a different field than `differential` (`E3`).
    #[track_caller]
    pub fn new(
        differential: Differential<F>,
        places: Vec<RationalPlace<F>>,
        limits: Limits,
    ) -> Result<Self, Error> {
        if places.is_empty() {
            return Err(Error::InvalidCurveParameters {
                reason: "SimplePoleDifferential requires at least one rational place",
            });
        }
        let field_tok = differential.function().field_token().clone();
        for p in &places {
            assert_same_field(
                "SimplePoleDifferential::new",
                &field_tok,
                p.as_place().field_token(),
            );
        }
        // Check distinctness.
        let mut keys: Vec<_> = places.iter().map(RationalPlace::key).collect();
        keys.sort();
        for w in keys.windows(2) {
            if w[0] == w[1] {
                return Err(Error::InvalidCurveParameters {
                    reason: "SimplePoleDifferential places must be distinct",
                });
            }
        }

        let mut residues = try_reserve_vec(places.len(), "simple pole residues")?;
        for p in &places {
            if differential.valuation(p.as_place())? != Valuation::Finite(-1) {
                return Err(Error::InvalidCurveParameters {
                    reason: "differential does not have a simple pole at every supplied place",
                });
            }
            let r = differential.residue_at_rational(p)?;
            if r.is_zero() {
                return Err(Error::InvalidCurveParameters {
                    reason: "simple pole differential has unexpected zero residue",
                });
            }
            residues.push(r);
        }
        let divisor = differential.divisor(limits)?;
        Ok(Self {
            differential,
            divisor,
            places,
            residues,
        })
    }

    /// Construct a canonical simple-pole differential `eta` having simple poles
    /// at every place in `places`.
    ///
    /// Uses the fast-path `dx / prod_{alpha in X(places)} (x - alpha)` whenever
    /// all places are finite unramified with zero different exponent (covering
    /// rational, Hermitian, Norm–Trace, Suzuki, and smooth affine curves), and
    /// falls back to constructing `eta in Omega(-sum P_i)` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `places` is empty or
    /// contains duplicates, or if no simple-pole differential exists in the
    /// searched space.
    ///
    /// # Panics
    ///
    /// Panics if any place belongs to a different function field (`E3`).
    #[track_caller]
    pub fn from_rational_places(
        field: &FunctionField<F>,
        places: Vec<RationalPlace<F>>,
        limits: Limits,
    ) -> Result<Self, Error> {
        if places.is_empty() {
            return Err(Error::InvalidCurveParameters {
                reason: "SimplePoleDifferential requires at least one rational place",
            });
        }
        for p in &places {
            assert_same_field(
                "SimplePoleDifferential::from_rational_places",
                field.field_token(),
                p.as_place().field_token(),
            );
        }

        // Fast path: all places finite with e == 1 and d == 0.
        let fast_eligible = places
            .iter()
            .all(|p| p.is_finite() && p.ramification_index() == 1 && p.different_exponent() == 0);
        if fast_eligible {
            let mut xs: Vec<Elem<F>> = places
                .iter()
                .map(|p| p.x_coordinate().expect("finite rational place has x"))
                .collect();
            xs.sort_by_key(|a| a.to_index());
            xs.dedup();
            let mut h = Polynomial::one()?;
            for alpha in xs {
                h = h.multiply_x_plus(alpha.neg())?;
            }
            let rf = crate::function::RationalFunction::new(Polynomial::one()?, h)?;
            let coeff = field.from_rational_function(rf)?;
            let eta = Differential::from_function(coeff);
            return Self::new(eta, places, limits);
        }

        // General fallback: search in Omega(-D - k * P_aux) for a differential
        // with simple poles at every P_i in `places`.
        let d_terms: Vec<(Place<F>, i64)> =
            places.iter().map(|p| (p.as_place().clone(), 1)).collect();
        let d_div = Divisor::from_terms(field, d_terms)?;
        let neg_d = d_div.neg()?;
        // Pick an auxiliary anchor place outside `places` if possible so we can
        // increase the pole allowance without affecting `places`!
        let aux_place = field
            .infinite_places()
            .iter()
            .find(|p| !places.iter().any(|rp| rp.as_place() == *p))
            .cloned();
        let pad = i64::try_from(2 * field.genus() + 2).unwrap_or(4);
        let search_div = match aux_place {
            Some(aux) => neg_d.sub(&Divisor::from_place(aux, pad))?,
            None => neg_d,
        };
        let omega_space = field.differential_space(&search_div, limits)?;
        let basis = omega_space.basis();
        if basis.is_empty() {
            return Err(Error::InvalidCurveParameters {
                reason: "could not construct simple-pole differential for supplied places",
            });
        }
        // Build a deterministic combination of basis differentials avoiding
        // vanishing at every P_i: evaluate residues of each basis element at all P_i.
        let mut res_rows: Vec<Vec<Elem<F>>> = try_reserve_vec(basis.len(), "omega basis residues")?;
        for w in basis {
            let mut row = try_reserve_vec(places.len(), "omega basis residue row")?;
            for p in &places {
                row.push(w.residue_at_rational(p)?);
            }
            res_rows.push(row);
        }
        let mut acc_res = vec![Elem::<F>::ZERO; places.len()];
        let mut acc_diff = Differential::zero(field)?;
        for (b_idx, row) in res_rows.iter().enumerate() {
            // Find scalar c in Fq such that acc_res[i] + c * row[i] != 0 for all i
            // where acc_res[i] != 0 || row[i] != 0.
            let q = <F as fgf::Field>::ORDER;
            let mut chosen = None;
            for idx in 1..q.min(1024) {
                let c = Elem::<F>::from_index(idx).expect("index < ORDER");
                let ok = acc_res.iter().zip(row.iter()).all(|(&a, &r)| {
                    if a.is_zero() && r.is_zero() {
                        true
                    } else {
                        !a.add(c.mul(r)).is_zero()
                    }
                });
                if ok {
                    chosen = Some(c);
                    break;
                }
            }
            if let Some(c) = chosen {
                for (a, &r) in acc_res.iter_mut().zip(row.iter()) {
                    *a = a.add(c.mul(r));
                }
                acc_diff = acc_diff.add(&basis[b_idx].scale(c))?;
                if acc_res.iter().all(|v| !v.is_zero()) {
                    break;
                }
            }
        }
        Self::new(acc_diff, places, limits)
    }

    /// The underlying differential `eta`.
    #[must_use]
    pub const fn differential(&self) -> &Differential<F> {
        &self.differential
    }

    /// Exact canonical divisor `(eta)` of degree `2g - 2`.
    #[must_use]
    pub const fn divisor(&self) -> &Divisor<F> {
        &self.divisor
    }

    /// Ordered rational places `[P_0, ..., P_{n-1}]` where `eta` has simple poles.
    #[must_use]
    pub fn places(&self) -> &[RationalPlace<F>] {
        &self.places
    }

    /// Nonzero local residues `[res_{P_0}(eta), ..., res_{P_{n-1}}(eta)]` in `Fq^times`.
    #[must_use]
    pub fn residues(&self) -> &[Elem<F>] {
        &self.residues
    }
}

/// Exact wild valuation `v_P(dx)` at `place` (`d(P | p)` for finite places,
/// `d(P | inf) - 2 * e(P | inf)` for infinite places).
pub(crate) fn dx_valuation_at_place<F: FieldBuffer>(place: &Place<F>) -> Result<i64, Error> {
    let d = crate::geometry::to_i64_checked(
        place.different_exponent(),
        "different exponent in dx valuation",
    )?;
    if place.is_infinite() {
        let e = crate::geometry::to_i64_checked(
            place.ramification_index(),
            "ramification index in dx valuation",
        )?;
        Ok(d - 2 * e)
    } else {
        Ok(d)
    }
}
