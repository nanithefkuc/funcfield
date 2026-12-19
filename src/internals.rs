//! Unstable implementation hooks for differential testing, backend tier
//! checks, and benchmarking (`K5`).
//!
//! No `SemVer` compatibility promise is made for any item in this module.

use alloc::sync::Arc;
use alloc::vec::Vec;

use fgf::{Backend, Elem, FieldBuffer, FieldElem};
use poly_ring::poly::BivariatePolynomial;

use crate::differential::Differential;
use crate::divisor::Divisor;
use crate::error::Error;
use crate::field::unified::FieldRep;
use crate::field::{FunctionField, RecursiveTower, SimpleExtension};
use crate::function::simple::SimpleElement;
use crate::function::{Function, FunctionVal};
use crate::identity::assert_same_field;
use crate::order::matrix_row_vec;
use crate::params::Limits;
use crate::place::Place;
use crate::space::RiemannRochSpace;
use crate::tower_rr::product_hess_tower_rr;

/// Active `fgf` SIMD backend selected for field `F`.
#[must_use]
pub fn active_backend_for<F: FieldBuffer>() -> Backend {
    fgf::backend_for::<F>()
}

/// Canonical tier name (e.g. `"v4x"`, `"v3_gfni_crypto"`, `"v3"`, `"v2"`,
/// `"scalar"`) of the active backend for field `F`.
#[must_use]
pub fn active_tier_name_for<F: FieldBuffer>() -> &'static str {
    fgf::backend_for::<F>().name()
}

/// Construct a [`SimpleExtension`] while bypassing the monic affine smoothness
/// fast path, forcing full Pohst–Zassenhaus Round-2 normalization.
///
/// # Errors
///
/// Returns the same errors as [`SimpleExtension::new`].
pub fn force_round2_simple<F: FieldBuffer>(
    equation: BivariatePolynomial<F>,
    limits: Limits,
) -> Result<SimpleExtension<F>, Error> {
    SimpleExtension::new_with_options(equation, true, limits)
}

/// Compute `L(divisor)` on a [`RecursiveTower`] via the independent bounded
/// product-basis Round-2 + Hess oracle, followed by identical `X7`
/// presentation-ambient flag RREF canonicalization.
///
/// # Errors
///
/// Returns [`Error::ResourceLimit`] if the total extension degree exceeds
/// `limits.max_extension_degree()`, or any algebraic error.
///
/// # Panics
///
/// Panics if `divisor` belongs to a different function field (`E3`).
#[track_caller]
pub fn force_product_hess_tower<F: FieldBuffer>(
    tower: &RecursiveTower<F>,
    divisor: &Divisor<F>,
    limits: Limits,
) -> Result<RiemannRochSpace<F>, Error> {
    let ff = tower.as_function_field();
    assert_same_field(
        "internals::force_product_hess_tower",
        ff.field_token(),
        divisor.field_token(),
    );
    let t = tower.data();
    let raw_elems = product_hess_tower_rr(&t.steps, t.level, divisor.terms(), limits)?;
    let raw_funcs: Vec<Function<F>> = raw_elems
        .into_iter()
        .map(|elem| Function::from_parts(Arc::clone(&ff.inner), FunctionVal::Tower(elem)))
        .collect();
    let anchor = divisor.canonical_anchor(&ff.infinite_places()[0]);
    RiemannRochSpace::from_raw_basis(&ff, divisor, anchor, &raw_funcs)
}

/// Return the computed `Fq[x]`-integral basis `omega_0, ..., omega_{n-1}` of
/// the finite maximal order `O_K` of a [`SimpleExtension`] as global functions.
///
/// # Errors
///
/// Returns [`Error::ReserveFailed`] on allocation failure.
pub fn integral_basis_simple<F: FieldBuffer>(
    ext: &SimpleExtension<F>,
) -> Result<Vec<Function<F>>, Error> {
    let ff = ext.as_function_field();
    let s = ext.data();
    let n = s.monic_eq.degree;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let row = matrix_row_vec(&s.finite_order.basis, i);
        let elem = SimpleElement::from_internal_y(&row, &s.finite_order.denom, &s.leading_y_coeff)?;
        out.push(Function::from_parts(
            Arc::clone(&ff.inner),
            FunctionVal::Simple(elem),
        ));
    }
    Ok(out)
}

/// Sum the traced residues `sum_{P in places} Res_{P/Fq}(diff)` for verifying
/// Cauchy's Residue Theorem (`== 0` when `places` covers all poles of `diff`).
///
/// # Errors
///
/// Returns [`Error`] on residue evaluation failure.
///
/// # Panics
///
/// Panics if any place belongs to a different field than `diff` (`E3`).
#[track_caller]
pub fn residue_sum<F: FieldBuffer>(
    diff: &Differential<F>,
    places: &[Place<F>],
) -> Result<Elem<F>, Error> {
    let mut acc = Elem::<F>::ZERO;
    for p in places {
        let r = diff.residue_trace(p)?;
        acc = acc.add(r);
    }
    Ok(acc)
}

/// Independent brute-force dimension oracle for `L(G)` on small simple
/// extensions by checking `Fq[x]`-linear combinations of the integral basis
/// against local principal-part constraints at `supp(G) union infinite_places`.
///
/// # Errors
///
/// Returns [`Error`] on algebra or resource failure.
///
/// # Panics
///
/// Panics if `divisor` does not belong to `field` (`E3`).
#[track_caller]
pub fn naive_riemann_roch_oracle<F: FieldBuffer>(
    field: &FunctionField<F>,
    divisor: &Divisor<F>,
    max_x_deg: usize,
    limits: Limits,
) -> Result<usize, Error> {
    assert_same_field(
        "internals::naive_riemann_roch_oracle",
        field.field_token(),
        divisor.field_token(),
    );
    let FieldRep::Simple(s) = &field.inner.rep else {
        return Ok(field.riemann_roch_space(divisor, limits)?.dimension());
    };
    let _ = s;
    // Build common finite denominator D_pos(x) = prod_{P fin, G_P > 0} p_P(x)^{ceil(G_P / e_P)}.
    let mut d_pos = poly_ring::poly::Polynomial::one()?;
    for (pl, c) in divisor.terms() {
        let c = *c;
        if c > 0
            && let Some(bp) = pl.base_prime()
        {
            let e = pl.ramification_index();
            let pow = usize::try_from(c).unwrap_or(0).div_ceil(e);
            d_pos = d_pos.multiply(&crate::order::poly_pow(bp, pow)?)?;
        }
    }
    let ext = field.as_simple().expect("simple rep");
    let int_basis = integral_basis_simple(&ext)?;
    let inv_d = field.from_rational_function(crate::function::RationalFunction::new(
        poly_ring::poly::Polynomial::one()?,
        d_pos,
    )?)?;
    let x_fn = field.x()?;

    // Candidate span: { (x^j / D_pos) * omega_i : 0 <= i < n, 0 <= j <= max_x_deg }.
    let mut cands = Vec::new();
    let mut x_pows = Vec::with_capacity(max_x_deg + 1);
    x_pows.push(field.one()?);
    for j in 1..=max_x_deg {
        x_pows.push(x_pows[j - 1].mul(&x_fn)?);
    }
    for om in &int_basis {
        let base = om.mul(&inv_d)?;
        for xp in &x_pows {
            cands.push(base.mul(xp)?);
        }
    }

    // Collect all places to enforce: infinite places + all places in fibres of supp(G)!
    let mut check_places: Vec<Place<F>> = field.infinite_places().to_vec();
    for (pl, c) in divisor.terms() {
        let c = *c;
        if c != 0
            && let Some(bp) = pl.base_prime()
        {
            let fibre = field.places_over_validated(bp, limits)?;
            for fp in fibre {
                if !check_places.contains(&fp) {
                    check_places.push(fp);
                }
            }
        }
    }

    let c_dim = cands.len();
    let mut rows: Vec<Vec<Elem<F>>> = Vec::new();
    for pl in &check_places {
        let min_exp = -divisor.coefficient(pl);
        let p_deg = pl.degree();
        let mut sers = Vec::with_capacity(c_dim);
        let mut min_v = min_exp;
        for f in &cands {
            let (_plan, s) = f.expand_ext_laurent(pl, min_exp)?;
            if let Some(v) = s.valuation()
                && v < min_v
            {
                min_v = v;
            }
            sers.push(s);
        }
        for exp in min_v..min_exp {
            for r in 0..p_deg {
                let mut row = alloc::vec![Elem::<F>::ZERO; c_dim];
                let mut nz = false;
                for (col, ser) in sers.iter().enumerate() {
                    let v = ser.coeff(exp).coefficient(r);
                    if !v.is_zero() {
                        row[col] = v;
                        nz = true;
                    }
                }
                if nz {
                    rows.push(row);
                }
            }
        }
    }

    let mat = crate::algebra::matrix_from_rows(&rows, c_dim)?;
    let ker = crate::algebra::right_kernel_vecs(mat)?;
    Ok(ker.len())
}
