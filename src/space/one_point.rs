//! One-point Weierstrass semigroup and Apéry `Fq[a]`-module bases
//! (`OnePointBasis<F>`) delegating multiplication internally to
//! `order_domain::semigroup::{NumericalSemigroup, AperyRelations, SemigroupAlgebra}`
//! and exposing vanishing-ideal `PolynomialMatrix<F>` and `EvaluationTable<F>`
//! exports (`X4`).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::Matrix;
use order_domain::eval::EvaluationTable;
use order_domain::semigroup::{AperyRelations, AperyTerm, NumericalSemigroup, SemigroupAlgebra};
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;

use crate::algebra::invert_square;
use crate::divisor::Divisor;
use crate::error::Error;
use crate::field::FunctionField;
use crate::function::Function;
use crate::geometry::{checked_mul, try_reserve_vec};
use crate::identity::assert_same_field;
use crate::params::Limits;
use crate::place::{PlaceValue, RationalPlace};
use crate::space::rr::RiemannRochSpace;

/// One-point Apéry basis at a rational pole `P` up to pole order `s`, bridging
/// `funcfield` directly to `order-domain` (`NumericalSemigroup`,
/// `AperyRelations`, `SemigroupAlgebra`, `EvaluationTable`) and `polymat`
/// (`vanishing_ideal_basis`) without duplicating semigroup multiplication (`X4`).
///
/// Explicitly distinguishes the canonical `X7` filtered basis of `L(s P)` from
/// the multiplicative Apéry basis `{ a^k * psi_r }` (`0 <= r < m_1`), exposing
/// the exact change-of-basis matrix between them.
#[derive(Clone)]
pub struct OnePointBasis<F: FieldBuffer> {
    field: FunctionField<F>,
    pole: RationalPlace<F>,
    max_pole_order: usize,
    space: RiemannRochSpace<F>,
    semigroup: NumericalSemigroup,
    relations: AperyRelations<F>,
    algebra: SemigroupAlgebra<F>,
    /// Module variable `a` of pole order `m_1` (smallest positive nongap).
    module_variable: Function<F>,
    /// Apéry generators `psi_0 = 1, psi_1, ..., psi_{m_1 - 1}` of pole orders
    /// `apery_set[0..m_1]`.
    apery_generators: Vec<Function<F>>,
    /// Multiplicative Apéry basis elements `phi_i = a^k * psi_r` ordered by
    /// ascending pole order `nongap(i) <= max_pole_order`.
    apery_basis: Vec<Function<F>>,
    /// `dim x dim` matrix `M` over `Fq` where column `j` expresses `apery_basis[j]`
    /// in the canonical `X7` basis `space.basis()`.
    apery_to_canonical: Matrix<F>,
    /// Inverse `M^{-1}` where column `j` expresses `space.basis()[j]` in
    /// `apery_basis`.
    canonical_to_apery: Matrix<F>,
}

impl<F: FieldBuffer> fmt::Debug for OnePointBasis<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnePointBasis")
            .field("pole", &self.pole)
            .field("max_pole_order", &self.max_pole_order)
            .field("multiplicity", &self.semigroup.multiplicity())
            .field("dimension", &self.apery_basis.len())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> OnePointBasis<F> {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn compute(
        field: &FunctionField<F>,
        pole: RationalPlace<F>,
        max_pole_order: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let g = field.genus();
        // To discover the full Weierstrass semigroup H(P) and Apéry set over m_1:
        // Every integer >= 2g is guaranteed to be a nongap (by Riemann-Roch,
        // ell(n P) - ell((n-1) P) = 1 for all n >= 2g).
        // Moreover, once we know m_1 <= g + 1, every residue class mod m_1 has
        // minimal representative a_r <= 2g + m_1 - 1!
        let discovery_bound = max_pole_order.max(3 * g + 2).max(2);
        let div_disc = Divisor::from_place(
            pole.as_place().clone(),
            crate::geometry::to_i64_checked(discovery_bound, "one-point discovery pole order")?,
        );
        let disc_space = field.riemann_roch_space(&div_disc, limits)?;
        let disc_poles: Vec<usize> = disc_space
            .pole_orders()
            .iter()
            .map(|&p| usize::try_from(p).expect("one-point pole orders are nonnegative"))
            .collect();
        debug_assert_eq!(disc_poles.first(), Some(&0));
        let m1 = *disc_poles
            .iter()
            .find(|&&p| p > 0)
            .ok_or(Error::InvalidCurveParameters {
                reason: "could not discover smallest positive Weierstrass nongap",
            })?;

        // Extract exact Apéry set: for each residue class r in 0..m1, find the
        // smallest nongap in disc_poles congruent to r mod m1.
        let mut apery_set = vec![usize::MAX; m1];
        let mut apery_gen_idx = vec![usize::MAX; m1];
        for (idx, &ord) in disc_poles.iter().enumerate() {
            let r = ord % m1;
            if apery_set[r] == usize::MAX {
                apery_set[r] = ord;
                apery_gen_idx[r] = idx;
            }
        }
        debug_assert!(apery_set.iter().all(|&a| a != usize::MAX));

        // Minimal semigroup generators: m1 plus every a_r (r >= 1) not already
        // generated by smaller elements! Passing `{m1} union {a_r : r >= 1}` to
        // `NumericalSemigroup::new` builds the exact numerical semigroup!
        let mut gens = Vec::with_capacity(m1);
        gens.push(m1);
        for &a in apery_set.iter().skip(1) {
            gens.push(a);
        }
        gens.sort_unstable();
        gens.dedup();

        // Compute the target space L(max_pole_order * P).
        let target_div = Divisor::from_place(
            pole.as_place().clone(),
            crate::geometry::to_i64_checked(max_pole_order, "one-point max pole order")?,
        );
        let space = if max_pole_order == discovery_bound {
            disc_space.clone()
        } else {
            field.riemann_roch_space(&target_div, limits)?
        };
        let target_dim = space.dimension();
        let od_limits = limits
            .to_order_domain()
            .with_max_horizon(target_dim.max(disc_poles.len()).max(2 * g + m1 + 2));
        let semigroup = NumericalSemigroup::new(&gens, target_dim.max(1), od_limits)?;
        debug_assert_eq!(semigroup.multiplicity(), m1);
        debug_assert_eq!(semigroup.apery_set(), apery_set.as_slice());

        // Select module variable `a` (pole order m1) and Apéry generators psi_r.
        let a_idx = disc_poles
            .iter()
            .position(|&p| p == m1)
            .expect("m1 is a nongap");
        let module_variable = disc_space.basis_function(a_idx).clone();
        let mut apery_generators = try_reserve_vec(m1, "apery generators")?;
        apery_generators.push(field.one()?);
        for &idx in apery_gen_idx.iter().skip(1) {
            apery_generators.push(disc_space.basis_function(idx).clone());
        }

        // Compute pairwise Apéry product relations psi_{r1} * psi_{r2} = sum c * a^k * psi_r
        // for all 1 <= r1 <= r2 < m1.
        let max_prod_order = if m1 > 1 {
            let max_a = *apery_set.iter().max().unwrap_or(&0);
            checked_mul(2, max_a, "apery product max pole order")?
        } else {
            0
        };
        let prod_space = if max_prod_order <= discovery_bound {
            disc_space.clone()
        } else {
            let prod_div = Divisor::from_place(
                pole.as_place().clone(),
                crate::geometry::to_i64_checked(max_prod_order, "apery product pole order")?,
            );
            field.riemann_roch_space(&prod_div, limits)?
        };

        // Build multiplicative Apéry basis up to `max_prod_order.max(max_pole_order)`
        // so we can solve exact Apéry expansions directly in `prod_space` coordinates!
        let max_needed_order = max_prod_order.max(max_pole_order);
        let prod_deg = usize::try_from(prod_space.divisor().degree().unwrap_or(0)).unwrap_or(0);
        let full_space = if max_needed_order == prod_deg {
            prod_space
        } else {
            let full_div = Divisor::from_place(
                pole.as_place().clone(),
                crate::geometry::to_i64_checked(max_needed_order, "apery full pole order")?,
            );
            field.riemann_roch_space(&full_div, limits)?
        };

        // Precompute powers of module variable `a^k` up to max_needed_order / m1.
        let max_k = max_needed_order / m1;
        let mut a_powers = try_reserve_vec(max_k + 1, "module variable powers")?;
        a_powers.push(field.one()?);
        for k in 1..=max_k {
            a_powers.push(a_powers[k - 1].mul(&module_variable)?);
        }

        let full_dim = full_space.dimension();
        let full_poles: Vec<usize> = full_space
            .pole_orders()
            .iter()
            .map(|&p| usize::try_from(p).expect("nonnegative pole order"))
            .collect();

        // Build multiplicative basis elements a^k * psi_r for every nongap <= max_needed_order
        // and express each in `full_space.basis()` to form the lower-triangular
        // change-of-basis matrix `full_apery_to_canon`.
        let mut full_apery_funcs = try_reserve_vec(full_dim, "full apery basis")?;
        let mut full_apery_rk = try_reserve_vec(full_dim, "full apery (r, k)")?;
        let mut full_apery_to_canon = Matrix::<F>::zeros(full_dim, full_dim)?;
        for (col, &ord) in full_poles.iter().enumerate() {
            let r = ord % m1;
            let k = (ord - apery_set[r]) / m1;
            let func = if k == 0 {
                apery_generators[r].clone()
            } else if r == 0 {
                a_powers[k].clone()
            } else {
                a_powers[k].mul(&apery_generators[r])?
            };
            let coords = full_space
                .coordinates_of(&func)?
                .ok_or(Error::GeometryOverflow {
                    resource: "apery basis coordinate projection",
                })?;
            for (row, &v) in coords.as_slice().iter().enumerate() {
                if !v.is_zero() {
                    full_apery_to_canon.set(row, col, v);
                }
            }
            full_apery_funcs.push(func);
            full_apery_rk.push((r, k));
        }

        let full_canon_to_apery =
            invert_square(full_apery_to_canon.clone())?.ok_or(Error::GeometryOverflow {
                resource: "singular apery basis change",
            })?;

        // Extract pairwise Apéry relations for 1 <= r1 <= r2 < m1!
        let mut pair_storage: Vec<(usize, usize, Vec<AperyTerm<F>>)> = Vec::new();
        for r1 in 1..m1 {
            for r2 in r1..m1 {
                let prod = apery_generators[r1].mul(&apery_generators[r2])?;
                let c_canon = full_space
                    .coordinates_of(&prod)?
                    .ok_or(Error::GeometryOverflow {
                        resource: "apery product outside pole bound",
                    })?;
                // Multiply full_canon_to_apery * c_canon to obtain exact Apéry terms!
                let mut terms = Vec::new();
                for (row, &(r3, k3)) in full_apery_rk.iter().enumerate().take(full_dim) {
                    let mut acc = Elem::<F>::ZERO;
                    for (col, &cv) in c_canon.as_slice().iter().enumerate() {
                        if !cv.is_zero() {
                            let m = full_canon_to_apery.get(row, col);
                            if !m.is_zero() {
                                acc = acc.add(m.mul(cv));
                            }
                        }
                    }
                    if !acc.is_zero() {
                        terms.push(AperyTerm::new(r3, k3, acc));
                    }
                }
                pair_storage.push((r1, r2, terms));
            }
        }

        let rel_slices: Vec<(usize, usize, &[AperyTerm<F>])> = pair_storage
            .iter()
            .map(|(r1, r2, v)| (*r1, *r2, v.as_slice()))
            .collect();
        let relations = AperyRelations::new(&semigroup, &rel_slices, od_limits)?;
        let algebra =
            SemigroupAlgebra::from_apery(semigroup.clone(), relations.clone(), od_limits)?;

        // Slice the target prefix `0..target_dim` for `apery_basis` and basis-change matrices.
        let apery_basis = full_apery_funcs[..target_dim].to_vec();
        let mut apery_to_canonical = Matrix::<F>::zeros(target_dim, target_dim)?;
        for (col, af) in apery_basis.iter().enumerate() {
            let coords = space.coordinates_of(af)?.ok_or(Error::GeometryOverflow {
                resource: "target apery basis coordinate projection",
            })?;
            for (row, &v) in coords.as_slice().iter().enumerate() {
                if !v.is_zero() {
                    apery_to_canonical.set(row, col, v);
                }
            }
        }
        let canonical_to_apery =
            invert_square(apery_to_canonical.clone())?.ok_or(Error::GeometryOverflow {
                resource: "singular target apery basis change",
            })?;

        Ok(Self {
            field: field.clone(),
            pole,
            max_pole_order,
            space,
            semigroup,
            relations,
            algebra,
            module_variable,
            apery_generators,
            apery_basis,
            apery_to_canonical,
            canonical_to_apery,
        })
    }

    /// Owning [`FunctionField`].
    #[must_use]
    pub const fn field(&self) -> &FunctionField<F> {
        &self.field
    }

    /// Rational pole place `P`.
    #[must_use]
    pub const fn pole(&self) -> &RationalPlace<F> {
        &self.pole
    }

    /// Pole order bound `s` of `L(s P)`.
    #[must_use]
    pub const fn max_pole_order(&self) -> usize {
        self.max_pole_order
    }

    /// Underlying canonical [`RiemannRochSpace`] `L(s P)`.
    #[must_use]
    pub const fn space(&self) -> &RiemannRochSpace<F> {
        &self.space
    }

    /// Weierstrass numerical semigroup `H(P)` exported as an `order-domain`
    /// [`NumericalSemigroup`].
    #[must_use]
    pub const fn semigroup(&self) -> &NumericalSemigroup {
        &self.semigroup
    }

    /// Canonical Apéry multiplication table exported as `order-domain`
    /// [`AperyRelations`].
    #[must_use]
    pub const fn apery_relations(&self) -> &AperyRelations<F> {
        &self.relations
    }

    /// Delegate multiplicative algebra exported as `order-domain`
    /// [`SemigroupAlgebra`].
    #[must_use]
    pub const fn semigroup_algebra(&self) -> &SemigroupAlgebra<F> {
        &self.algebra
    }

    /// Clone a standalone [`SemigroupAlgebra`] for `order-domain` / `fengrao-engine`
    /// / `gs-engine` consumers.
    #[must_use]
    pub fn to_semigroup_algebra(&self) -> SemigroupAlgebra<F> {
        self.algebra.clone()
    }

    /// Module variable `a in L(m_1 P)` of minimal positive pole order `m_1`.
    #[must_use]
    pub const fn module_variable(&self) -> &Function<F> {
        &self.module_variable
    }

    /// Borrow Apéry generator `psi_r` (`0 <= r < multiplicity`).
    ///
    /// # Panics
    ///
    /// Panics if `r >= self.semigroup().multiplicity()` (`E3`).
    #[must_use]
    #[track_caller]
    pub fn apery_generator(&self, r: usize) -> &Function<F> {
        assert!(
            r < self.apery_generators.len(),
            "OnePointBasis::apery_generator: residue {r} out of bounds for multiplicity {}",
            self.apery_generators.len()
        );
        &self.apery_generators[r]
    }

    /// Multiplicative Apéry basis `[phi_0, ..., phi_{ell - 1}]` (`phi_i = a^k * psi_r`)
    /// matching `semigroup().nongap(i)`.
    #[must_use]
    pub fn apery_basis(&self) -> &[Function<F>] {
        &self.apery_basis
    }

    /// Change-of-basis matrix `M` (`dim x dim`) whose column `j` expresses
    /// `apery_basis()[j]` in `space().basis()`.
    #[must_use]
    pub const fn apery_to_canonical_matrix(&self) -> &Matrix<F> {
        &self.apery_to_canonical
    }

    /// Inverse change-of-basis matrix `M^{-1}` (`dim x dim`) whose column `j`
    /// expresses `space().basis()[j]` in `apery_basis()`.
    #[must_use]
    pub const fn canonical_to_apery_matrix(&self) -> &Matrix<F> {
        &self.canonical_to_apery
    }

    /// Export the basis-major 32-byte-pitched [`EvaluationTable`] for the
    /// multiplicative Apéry basis `[phi_0, ..., phi_{ell - 1}]` at `places`,
    /// directly consumable by `order-domain` and `fengrao-engine`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if `places` is empty or
    /// includes `self.pole()`, or [`Error::ResourceLimit`] / [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if any place belongs to a different function field (`E3`).
    #[track_caller]
    pub fn to_evaluation_table(
        &self,
        places: &[RationalPlace<F>],
        limits: Limits,
    ) -> Result<EvaluationTable<F>, Error> {
        if places.is_empty() {
            return Err(Error::InvalidCurveParameters {
                reason: "evaluation place list cannot be empty",
            });
        }
        for p in places {
            assert_same_field(
                "OnePointBasis::to_evaluation_table",
                self.field.field_token(),
                p.as_place().field_token(),
            );
        }
        let mut rows: Vec<Vec<Elem<F>>> =
            try_reserve_vec(self.apery_basis.len(), "apery eval rows")?;
        for phi in &self.apery_basis {
            let mut row = try_reserve_vec(places.len(), "apery eval row")?;
            for p in places {
                match phi.evaluate_rational(p)? {
                    PlaceValue::Finite(v) => row.push(v),
                    PlaceValue::Pole => {
                        return Err(Error::InvalidCurveParameters {
                            reason: "evaluation place is a pole of an Apéry basis function",
                        });
                    }
                }
            }
            rows.push(row);
        }
        let slices: Vec<&[Elem<F>]> = rows.iter().map(Vec::as_slice).collect();
        let od_limits = limits
            .to_order_domain()
            .with_max_horizon(self.apery_basis.len().max(limits.max_divisor_degree()));
        Ok(EvaluationTable::from_rows(&slices, od_limits)?)
    }

    /// Build a canonical shifted Popov `Fq[a]`-module basis (as a `m_1 x m_1`
    /// [`PolynomialMatrix`] in the module variable `a`) of the vanishing ideal
    /// `I(places) = { f in Fq[a][psi_0, ..., psi_{m_1 - 1}] : f(P_i) == 0 forall i }`
    /// with pole-order column shifts `apery_set()`, directly feeding
    /// `gs-engine` curve interpolation!
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveParameters`] if any place is a pole of `a`
    /// or `psi_r`.
    ///
    /// # Panics
    ///
    /// Panics if any place belongs to a different function field (`E3`).
    #[track_caller]
    pub fn vanishing_ideal_basis(
        &self,
        places: &[RationalPlace<F>],
    ) -> Result<PolynomialMatrix<F>, Error> {
        for p in places {
            assert_same_field(
                "OnePointBasis::vanishing_ideal_basis",
                self.field.field_token(),
                p.as_place().field_token(),
            );
        }
        let m1 = self.semigroup.multiplicity();
        let shifts = self.semigroup.apery_set();
        if places.is_empty() {
            return Ok(PolynomialMatrix::identity(m1)?);
        }

        // For each rational place P_i, evaluate a_i = a(P_i) and psi_r(P_i) for r = 0..m1.
        // A row [p_0(a), ..., p_{m1-1}(a)] vanishes at P_i iff
        // sum_r p_r(a_i) * psi_r(P_i) == 0.
        // Maintain an m1 x m1 Fq[a]-basis M (initially I_{m1}); for each place P_i,
        // compute row evaluations e_k = M_k(P_i) in Fq:
        // - pick pivot row p with e_p != 0 (smallest shifted row degree),
        // - replace every other row k != p with M_k - (e_k / e_p) * M_p,
        // - multiply pivot row p by (a - a_i)!
        // Finally reduce to canonical Popov form under shifts `apery_set()`!
        let mut basis: Vec<Vec<Polynomial<F>>> = try_reserve_vec(m1, "vanishing ideal rows")?;
        for r in 0..m1 {
            let mut row = vec![Polynomial::zero(); m1];
            row[r] = Polynomial::one()?;
            basis.push(row);
        }

        for place in places {
            let PlaceValue::Finite(a_val) = self.module_variable.evaluate_rational(place)? else {
                return Err(Error::InvalidCurveParameters {
                    reason: "vanishing ideal place is a pole of module variable",
                });
            };
            let mut psi_vals = try_reserve_vec(m1, "psi evaluations")?;
            for psi in &self.apery_generators {
                let PlaceValue::Finite(v) = psi.evaluate_rational(place)? else {
                    return Err(Error::InvalidCurveParameters {
                        reason: "vanishing ideal place is a pole of Apéry generator",
                    });
                };
                psi_vals.push(v);
            }

            // Evaluate each current basis row at `place`.
            let mut evals = try_reserve_vec(m1, "row evaluations")?;
            for row in &basis {
                let mut acc = Elem::<F>::ZERO;
                for (poly, &pv) in row.iter().zip(psi_vals.iter()) {
                    if !poly.is_zero() && !pv.is_zero() {
                        acc = acc.add(poly.evaluate(a_val).mul(pv));
                    }
                }
                evals.push(acc);
            }

            // Pick pivot row with nonzero evaluation and smallest shifted row degree.
            let mut pivot: Option<(usize, usize)> = None;
            for (r, (&ev, row)) in evals.iter().zip(basis.iter()).enumerate() {
                if ev.is_zero() {
                    continue;
                }
                let rdeg = row
                    .iter()
                    .zip(shifts.iter())
                    .filter_map(|(p, &sh)| p.degree().map(|d| d * m1 + sh))
                    .max()
                    .unwrap_or(0);
                if pivot.is_none_or(|(_, best)| rdeg < best) {
                    pivot = Some((r, rdeg));
                }
            }
            let Some((piv_r, _)) = pivot else {
                continue;
            };

            let piv_inv = evals[piv_r].inv();
            let piv_row = basis[piv_r].clone();
            for (r, row) in basis.iter_mut().enumerate() {
                if r == piv_r {
                    // Multiply pivot row by (a - a_val).
                    for poly in row.iter_mut() {
                        if !poly.is_zero() {
                            *poly = poly.multiply_x_plus(a_val.neg())?;
                        }
                    }
                } else if !evals[r].is_zero() {
                    let ratio = evals[r].mul(piv_inv);
                    for (dst, src) in row.iter_mut().zip(piv_row.iter()) {
                        if !src.is_zero() {
                            let sub_term = src.scaled(ratio);
                            dst.sub_assign(&sub_term)?;
                        }
                    }
                }
            }
        }

        let mut entries =
            try_reserve_vec(checked_mul(m1, m1, "vanishing ideal entries")?, "entries")?;
        for row in basis {
            entries.extend(row);
        }
        let mut mat = PolynomialMatrix::from_entries(m1, m1, entries)?;
        // Note: pole order of a^d * psi_r is d * m1 + apery[r].
        // Scaling shifts into polymat's degree shifts: notice that since
        // shifts[r] = apery[r] and every column polynomial is in a (weight m1),
        // floor(apery[r] / m1) preserves column order up to remainder r; to get
        // exact weighted Popov order we use shifts `apery[r] / m1`? Wait:
        // in polymat, shifted degree of entry p_r(a) is deg(p_r) + shift[r].
        // With `shift[r] = apery[r] / m1`, Wait: if `apery[r] = q_r * m1 + r`,
        // then `deg(p_r) * m1 + apery[r] = (deg(p_r) + q_r) * m1 + r`, which is
        // STRICTLY ORDERED by `(deg(p_r) + q_r, r)` — WHICH IS LITERALLY
        // `polymat`'s TIE-BREAKING RULE (larger column index breaks equal shifted
        // degree ties)!!
        let poly_shifts: Vec<usize> = shifts.iter().map(|&a| a / m1).collect();
        mat.reduce_popov(&poly_shifts)?;
        Ok(mat)
    }
}
