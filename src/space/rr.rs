//! Riemann–Roch spaces `L(G)` with `X7` presentation-ambient flag RREF
//! canonical bases, coordinate extraction, membership, and reconstruction.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::Matrix;
use poly_ring::poly::Polynomial;

use crate::algebra::solve_linear;
use crate::divisor::Divisor;
use crate::error::Error;
use crate::field::FunctionField;
use crate::field::unified::FieldRep;
use crate::function::rational::RationalFunction;
use crate::function::simple::SimpleElement;
use crate::function::{Function, FunctionVal};
use crate::geometry::{checked_mul, try_reserve_vec};
use crate::hess::{build_divisor_ideal, canonicalize_ambient_flag, hess_intersect, poly_lcm};
use crate::identity::{FieldToken, SpaceToken, assert_same_field, assert_same_space};
use crate::order::PrimeIdealData;
use crate::params::Limits;
use crate::place::place::PlaceBranch;
use crate::place::{LocalParameter, Place, RationalPlace, Valuation};
use crate::space::coords::Coordinates;
use crate::space::eval::EvaluationPlan;
use crate::space::jet_map::LocalJetMap;
use crate::tower_rr::{
    eval_tower_elems_at_place, rational_rr_functions, relative_tower_riemann_roch,
};

/// The finite-dimensional `Fq`-vector space
/// `L(G) = { f in K : (f) + G >= 0 } union { 0 }`.
///
/// The stored basis is canonically normalized via `X7` presentation-ambient
/// flag RREF along the ascending pole-order flag at `anchor_place()`, making
/// it strictly independent of uniformizer choice and internal solver route.
#[derive(Clone)]
pub struct RiemannRochSpace<F: FieldBuffer> {
    field: FunctionField<F>,
    space_token: SpaceToken,
    divisor: Divisor<F>,
    anchor_place: Place<F>,
    basis: Vec<Function<F>>,
    pole_orders: Vec<i64>,
    /// Precomputed ambient linear basis projection data for `coordinates_of`:
    /// `(sub_denom, deg_stride, ambient_dim, basis_matrix)` where column `m`
    /// is the flattened ambient vector of `basis[m]` over `sub_denom`.
    coord_solver: Option<CoordSolver<F>>,
}

type ValLead<F> = Option<(i64, Vec<Elem<F>>)>;

#[derive(Clone, Debug)]
struct CoordSolver<F: FieldBuffer> {
    sub_denom: Polynomial<F>,
    deg_stride: usize,
    ambient_dim: usize,
    basis_matrix: Matrix<F>,
}

impl<F: FieldBuffer> fmt::Debug for RiemannRochSpace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RiemannRochSpace")
            .field("dimension", &self.basis.len())
            .field("anchor_place", &self.anchor_place)
            .field("pole_orders", &self.pole_orders)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> PartialEq for RiemannRochSpace<F> {
    fn eq(&self, other: &Self) -> bool {
        self.space_token.same(&other.space_token)
    }
}

impl<F: FieldBuffer> Eq for RiemannRochSpace<F> {}

impl<F: FieldBuffer> RiemannRochSpace<F> {
    pub(crate) fn compute(
        field: &FunctionField<F>,
        divisor: &Divisor<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let deg_g = divisor.degree()?;
        let abs_deg = usize::try_from(deg_g.unsigned_abs()).unwrap_or(usize::MAX);
        limits.check_divisor_degree(abs_deg)?;
        let anchor = divisor.canonical_anchor(&field.infinite_places()[0]);

        // Negative-degree divisor always has zero-dimensional Riemann-Roch space!
        if deg_g < 0 {
            return Ok(Self {
                field: field.clone(),
                space_token: SpaceToken::new(),
                divisor: divisor.clone(),
                anchor_place: anchor,
                basis: Vec::new(),
                pole_orders: Vec::new(),
                coord_solver: None,
            });
        }

        let raw_funcs: Vec<Function<F>> = match &field.inner.rep {
            FieldRep::Rational(_) => {
                let rfs = rational_rr_functions(divisor.terms(), limits)?;
                rfs.into_iter()
                    .map(|rf| {
                        Function::from_parts(Arc::clone(&field.inner), FunctionVal::Rational(rf))
                    })
                    .collect()
            }
            FieldRep::Simple(s) => {
                let mut fin_entries: Vec<(&PrimeIdealData<F>, i64, bool)> = Vec::new();
                let mut inf_entries: Vec<(&PrimeIdealData<F>, i64, bool)> = Vec::new();
                for (pl, coeff) in divisor.terms() {
                    if *coeff == 0 {
                        continue;
                    }
                    let PlaceBranch::Simple {
                        is_infinite,
                        prime_data,
                        is_sole_in_fibre,
                        ..
                    } = &pl.inner.branch
                    else {
                        unreachable!("simple field divisor holds simple places");
                    };
                    if *is_infinite {
                        inf_entries.push((prime_data, *coeff, *is_sole_in_fibre));
                    } else {
                        fin_entries.push((prime_data, *coeff, *is_sole_in_fibre));
                    }
                }
                let fin_ideal = build_divisor_ideal(&s.finite_order, &fin_entries)?;
                let inf_ideal = build_divisor_ideal(&s.infinite_order, &inf_entries)?;
                let hess = hess_intersect(
                    &s.finite_order,
                    &s.infinite_order,
                    s.k_inf,
                    &fin_ideal,
                    &inf_ideal,
                    limits,
                )?;
                let mut funcs = try_reserve_vec(hess.basis_y.len(), "simple RR raw basis")?;
                for (y_num, y_den) in &hess.basis_y {
                    let elem = SimpleElement::from_internal_y(y_num, y_den, &s.leading_y_coeff)?;
                    funcs.push(Function::from_parts(
                        Arc::clone(&field.inner),
                        FunctionVal::Simple(elem),
                    ));
                }
                funcs
            }
            FieldRep::Tower(t) => {
                let raw_elems = relative_tower_riemann_roch(
                    &t.steps,
                    t.level,
                    divisor.terms(),
                    &t.ramified_base_primes,
                    limits,
                )?;
                raw_elems
                    .into_iter()
                    .map(|elem| {
                        Function::from_parts(Arc::clone(&field.inner), FunctionVal::Tower(elem))
                    })
                    .collect()
            }
        };

        Self::from_raw_basis(field, divisor, anchor, &raw_funcs)
    }

    /// Normalize an arbitrary spanning basis `raw_funcs` of `L(divisor)` via
    /// `X7` presentation-ambient flag RREF into a canonical `RiemannRochSpace`.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn from_raw_basis(
        field: &FunctionField<F>,
        divisor: &Divisor<F>,
        anchor: Place<F>,
        raw_funcs: &[Function<F>],
    ) -> Result<Self, Error> {
        if raw_funcs.is_empty() {
            return Ok(Self {
                field: field.clone(),
                space_token: SpaceToken::new(),
                divisor: divisor.clone(),
                anchor_place: anchor,
                basis: Vec::new(),
                pole_orders: Vec::new(),
                coord_solver: None,
            });
        }

        // Convert raw basis to ambient presentation coordinates (for high-height
        // towers where `prod step_degrees` would overflow or blow up, skip dense
        // ambient flattening ONLY if product degree exceeds 4096; wait: for all
        // spaces with moderate product degree, run full X7 ambient flag RREF!).
        let raw_ambient: Vec<Vec<RationalFunction<F>>> = raw_funcs
            .iter()
            .map(Function::to_ambient_vec)
            .collect::<Result<_, _>>()?;

        // Compute leading-residue oracle at `anchor` for linear combinations of
        // `raw_funcs` using exact local expansions in kappa(anchor)((t_anchor))!
        let p_deg = anchor.degree();
        let (canon_ambient, pole_orders, _raw_to_canon) = if let FieldRep::Tower(t) =
            &field.inner.rep
        {
            // For every nonzero f in L(G), (f) + G >= 0 implies
            // v_{P^*}(f) <= floor(deg(G) / deg(P^*)) - G_{P^*}, so pre-expanding
            // `raw_funcs` ONCE at `anchor` up to `bound + 2` determines `(v, lead)`
            // for EVERY nonzero linear combination directly without global
            // uniformizer powering!
            let deg_g = divisor.degree()?;
            let p_deg_i64 = i64::try_from(p_deg).unwrap_or(1);
            let max_val = deg_g.div_euclid(p_deg_i64) - divisor.coefficient(&anchor) + 4;
            let raw_elems: Vec<crate::function::tower::TowerElement<F>> = raw_funcs
                .iter()
                .map(|f| {
                    f.as_tower()
                        .expect("tower field holds tower functions")
                        .clone()
                })
                .collect();
            let (plan, raw_series) =
                eval_tower_elems_at_place(&t.steps, &anchor, &raw_elems, max_val)?;
            canonicalize_ambient_flag(
                &raw_ambient,
                p_deg,
                |comb: &[Elem<F>]| -> Result<ValLead<F>, Error> {
                    let mut acc: Option<crate::tower_rr::ExtLaurent<F>> = None;
                    for (ser, &c) in raw_series.iter().zip(comb.iter()) {
                        if c.is_zero() {
                            continue;
                        }
                        let c_ser = crate::tower_rr::ExtLaurent::base_scalar(c, ser.cutoff, &plan)?;
                        let scaled = ser.mul(&c_ser, &plan)?;
                        acc = Some(match acc {
                            None => scaled,
                            Some(prev) => prev.add(&scaled, &plan)?,
                        });
                    }
                    let Some(sum_ser) = acc else {
                        return Ok(None);
                    };
                    let Some(v) = sum_ser.valuation() else {
                        return Ok(None);
                    };
                    let lead_poly = sum_ser.coeff(v);
                    let mut lead = vec![Elem::<F>::ZERO; p_deg];
                    for (r, slot) in lead.iter_mut().enumerate() {
                        *slot = lead_poly.coefficient(r);
                    }
                    Ok(Some((v, lead)))
                },
            )?
        } else {
            let u_anchor = field.uniformizer(&anchor)?;
            canonicalize_ambient_flag(
                &raw_ambient,
                p_deg,
                |comb: &[Elem<F>]| -> Result<ValLead<F>, Error> {
                    let mut acc = field.zero()?;
                    for (f, &c) in raw_funcs.iter().zip(comb.iter()) {
                        if !c.is_zero() {
                            acc = acc.add(&f.scale(c))?;
                        }
                    }
                    if acc.is_zero() {
                        return Ok(None);
                    }
                    let Valuation::Finite(v) = acc.valuation(&anchor)? else {
                        return Ok(None);
                    };
                    // Leading residue = (acc * t^{-v})(anchor) in kappa(anchor) ~= Fq^{p_deg}.
                    let shifted = if v == 0 {
                        acc
                    } else {
                        let t_pow = u_anchor.pow(-v)?;
                        acc.mul(&t_pow)?
                    };
                    let res_poly = match shifted.evaluate(&anchor)? {
                        crate::place::PlaceValue::Finite(r) => r.as_polynomial().clone(),
                        crate::place::PlaceValue::Pole => {
                            return Err(Error::GeometryOverflow {
                                resource: "unexpected pole after uniformizer shift",
                            });
                        }
                    };
                    let mut lead = vec![Elem::<F>::ZERO; p_deg];
                    for (r, slot) in lead.iter_mut().enumerate() {
                        *slot = res_poly.coefficient(r);
                    }
                    Ok(Some((v, lead)))
                },
            )?
        };

        let mut basis = try_reserve_vec(canon_ambient.len(), "canonical RR basis")?;
        for amb in &canon_ambient {
            basis.push(Function::from_ambient_vec(field, amb.clone())?);
        }

        let coord_solver = Some(build_coord_solver(&canon_ambient)?);
        Ok(Self {
            field: field.clone(),
            space_token: SpaceToken::new(),
            divisor: divisor.clone(),
            anchor_place: anchor,
            basis,
            pole_orders,
            coord_solver,
        })
    }

    pub(crate) fn field_token(&self) -> &FieldToken {
        self.field.field_token()
    }

    pub(crate) fn space_token(&self) -> &SpaceToken {
        &self.space_token
    }

    /// Owning [`FunctionField`].
    #[must_use]
    pub fn field(&self) -> &FunctionField<F> {
        &self.field
    }

    /// Defining divisor `G` of `L(G)`.
    #[must_use]
    pub const fn divisor(&self) -> &Divisor<F> {
        &self.divisor
    }

    /// Canonical anchor place `P^*` defining the ascending pole-order flag.
    #[must_use]
    pub const fn anchor_place(&self) -> &Place<F> {
        &self.anchor_place
    }

    /// Dimension `ell(G) = dim_{Fq} L(G)`.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.basis.len()
    }

    /// Whether `L(G) = { 0 }`.
    #[must_use]
    pub fn is_zero_space(&self) -> bool {
        self.basis.is_empty()
    }

    /// Canonical `X7` basis `[b_0, ..., b_{ell - 1}]` of `L(G)`.
    #[must_use]
    pub fn basis(&self) -> &[Function<F>] {
        &self.basis
    }

    /// Pole order `-v_{P^*}(b_m)` of each canonical basis function at
    /// `anchor_place()`, in nondecreasing order.
    #[must_use]
    pub fn pole_orders(&self) -> &[i64] {
        &self.pole_orders
    }

    /// Borrow basis function `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.dimension()` (`E3`).
    #[must_use]
    #[track_caller]
    pub fn basis_function(&self, index: usize) -> &Function<F> {
        assert!(
            index < self.basis.len(),
            "RiemannRochSpace::basis_function: index {index} out of bounds for dimension {}",
            self.basis.len()
        );
        &self.basis[index]
    }

    /// Build space-tagged [`Coordinates`] from a slice of length `dimension()`.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != self.dimension()` (`E3`).
    #[must_use]
    #[track_caller]
    pub fn coordinates(&self, values: &[Elem<F>]) -> Coordinates<F> {
        assert_eq!(
            values.len(),
            self.basis.len(),
            "RiemannRochSpace::coordinates: slice length ({}) != space dimension ({})",
            values.len(),
            self.basis.len()
        );
        Coordinates::new(self.space_token.clone(), values.to_vec())
    }

    /// Reconstruct the global function `sum_m coords[m] * b_m in L(G)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `coords` belongs to a different Riemann–Roch space (`E3`).
    #[track_caller]
    pub fn reconstruct(&self, coords: &Coordinates<F>) -> Result<Function<F>, Error> {
        assert_same_space(
            "RiemannRochSpace::reconstruct",
            &self.space_token,
            coords.space_token(),
        );
        let mut acc = self.field.zero()?;
        for (b, &c) in self.basis.iter().zip(coords.as_slice().iter()) {
            if !c.is_zero() {
                acc = acc.add(&b.scale(c))?;
            }
        }
        Ok(acc)
    }

    /// Express `func` in the canonical basis of `L(G)`, returning `Ok(None)`
    /// if `func` does not lie in `L(G)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on algebra or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `func` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn coordinates_of(&self, func: &Function<F>) -> Result<Option<Coordinates<F>>, Error> {
        assert_same_field(
            "RiemannRochSpace::coordinates_of",
            self.field_token(),
            func.field_token(),
        );
        if func.is_zero() {
            return Ok(Some(Coordinates::new(
                self.space_token.clone(),
                vec![Elem::<F>::ZERO; self.basis.len()],
            )));
        }
        let Some(solver) = &self.coord_solver else {
            return Ok(None);
        };
        let amb = func.to_ambient_vec()?;
        let flat_width = checked_mul(solver.ambient_dim, solver.deg_stride, "coord rhs width")?;
        let mut rhs = vec![Elem::<F>::ZERO; flat_width];
        for (j, rf) in amb.iter().enumerate() {
            if rf.is_zero() {
                continue;
            }
            // Check denominator divides sub_denom; if not, func cannot lie in span(basis)!
            let mut q = Polynomial::zero();
            let mut r = Polynomial::zero();
            solver
                .sub_denom
                .div_rem_into(rf.denominator(), &mut q, &mut r)
                .map_err(|_| Error::GeometryOverflow {
                    resource: "coordinate denominator check",
                })?;
            if !r.is_zero() {
                return Ok(None);
            }
            let cleared = rf.numerator().multiply(&q)?;
            if cleared.degree().is_some_and(|d| d >= solver.deg_stride) {
                return Ok(None);
            }
            let base = j * solver.deg_stride;
            if let Some(deg) = cleared.degree() {
                for d in 0..=deg {
                    rhs[base + d] = cleared.coefficient(d);
                }
            }
        }
        let Some(sol) = solve_linear(solver.basis_matrix.clone(), &rhs)? else {
            return Ok(None);
        };
        Ok(Some(Coordinates::new(self.space_token.clone(), sol)))
    }

    /// Test whether `func` lies in `L(G)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on algebra or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `func` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn contains(&self, func: &Function<F>) -> Result<bool, Error> {
        Ok(self.coordinates_of(func)?.is_some())
    }

    /// Prepare a reusable [`EvaluationPlan`] for evaluating elements of this
    /// space at an ordered list of rational places (disjoint from poles of `L(G)`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if any place is a pole of a
    /// basis function or if duplicate places are rejected by validation, or
    /// [`Error::ResourceLimit`] if the evaluation matrix exceeds `limits`.
    ///
    /// # Panics
    ///
    /// Panics if any place belongs to a different function field (`E3`).
    #[track_caller]
    pub fn evaluation_plan(
        &self,
        places: Vec<RationalPlace<F>>,
        limits: Limits,
    ) -> Result<EvaluationPlan<F>, Error> {
        EvaluationPlan::new(self, places, limits)
    }

    /// Prepare a [`LocalJetMap`] expanding elements of this space at a rational
    /// place `param.place()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on expansion or resource failure.
    ///
    /// # Panics
    ///
    /// Panics if `param` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn local_jet_map(
        &self,
        param: LocalParameter<F>,
        limits: Limits,
    ) -> Result<LocalJetMap<F>, Error> {
        LocalJetMap::new(self, param, limits)
    }
}

fn build_coord_solver<F: FieldBuffer>(
    canon_ambient: &[Vec<RationalFunction<F>>],
) -> Result<CoordSolver<F>, Error> {
    let ell = canon_ambient.len();
    let ambient_dim = canon_ambient[0].len();
    let mut sub_denom = Polynomial::one()?;
    for row in canon_ambient {
        for rf in row {
            sub_denom = poly_lcm(&sub_denom, rf.denominator())?;
        }
    }
    let mut cleared: Vec<Vec<Polynomial<F>>> = try_reserve_vec(ell, "coord solver cleared")?;
    let mut max_deg = 0_usize;
    for row in canon_ambient {
        let mut crow = try_reserve_vec(ambient_dim, "coord solver row")?;
        for rf in row {
            if rf.is_zero() {
                crow.push(Polynomial::zero());
            } else {
                let mult = crate::geometry::divide_exact_checked(
                    &sub_denom,
                    rf.denominator(),
                    "coord solver denom",
                )?;
                let p = rf.numerator().multiply(&mult)?;
                if let Some(d) = p.degree() {
                    max_deg = max_deg.max(d);
                }
                crow.push(p);
            }
        }
        cleared.push(crow);
    }
    let deg_stride = max_deg + 1;
    let width = checked_mul(ambient_dim, deg_stride, "coord solver width")?;
    let mut basis_matrix = Matrix::<F>::zeros(width, ell)?;
    for (col, crow) in cleared.iter().enumerate() {
        for (j, poly) in crow.iter().enumerate() {
            let base = j * deg_stride;
            if let Some(deg) = poly.degree() {
                for d in 0..=deg {
                    let v = poly.coefficient(d);
                    if !v.is_zero() {
                        basis_matrix.set(base + d, col, v);
                    }
                }
            }
        }
    }
    Ok(CoordSolver {
        sub_denom,
        deg_stride,
        ambient_dim,
        basis_matrix,
    })
}
