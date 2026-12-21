//! Hess (2002) lattice-reduction Riemann–Roch engine, simultaneous
//! irreducibility/constants/genus certification, and `X7` presentation-ambient
//! flag RREF canonicalization.

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::{Matrix, Ple, SolveScratch};
use poly_ring::poly::Polynomial;
use polymat::PolynomialMatrix;

use crate::algebra::{FiniteAlgebra, right_kernel_vecs, rref_rows, solve_linear, solve_with_ple};
use crate::error::Error;
use crate::function::rational::{RationalFunction, poly_prime_valuation};
use crate::geometry::{
    checked_add, checked_mul, divide_exact_checked, to_i64_checked, to_usize_checked,
    try_reserve_vec,
};
use crate::order::{
    FractionalIdeal, Order, invert_poly_matrix_bareiss, matrix_row_vec, reduce_poly_vec_fraction,
};
use crate::params::Limits;

/// Output of Hess lattice reduction `I_fin(G) ∩ I_inf(G)`.
#[derive(Clone, Debug)]
pub(crate) struct HessResult<F: FieldBuffer> {
    /// Reduced Hess row degrees `r_i = rdeg_i(R') - deg(delta)` (`0 <= i < n`).
    pub(crate) row_degrees: Vec<i64>,
    /// Basis elements in internal monic `Y`-coordinates: each entry is
    /// `(y_num, y_den)` representing `(1 / y_den(x)) * sum_j y_num[j](x) Y^j`.
    pub(crate) basis_y: Vec<(Vec<Polynomial<F>>, Polynomial<F>)>,
}

/// Intersect a finite fractional ideal `fin_ideal` (in `fin_order`'s `omega`-basis)
/// with an infinite fractional ideal `inf_ideal` (in `inf_order`'s `eta`-basis)
/// using Hess's weak-Popov lattice reduction over `Fq[x]`.
#[allow(clippy::too_many_lines)]
pub(crate) fn hess_intersect<F: FieldBuffer>(
    fin_order: &Order<F>,
    inf_order: &Order<F>,
    k_inf: usize,
    fin_ideal: &FractionalIdeal<F>,
    inf_ideal: &FractionalIdeal<F>,
    limits: Limits,
) -> Result<HessResult<F>, Error> {
    let n = fin_order.degree();
    debug_assert_eq!(n, inf_order.degree());

    // 1. Finite lattice A(x) = (1 / d_fin(x)) * A_raw(x) * Y.
    let mut a_raw = PolynomialMatrix::zeros(n, n)?;
    fin_ideal.basis.mul_into(&fin_order.basis, &mut a_raw)?;
    let d_fin = fin_ideal.denom.multiply(&fin_order.denom)?;

    // 2. Infinite lattice B(u) = (1 / d_inf(u)) * B_z(u) * Z, where Z = u^{k_inf} Y.
    let mut b_z = PolynomialMatrix::zeros(n, n)?;
    inf_ideal.basis.mul_into(&inf_order.basis, &mut b_z)?;
    let d_inf_full = inf_ideal.denom.multiply(&inf_order.denom)?;
    let u_poly = Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
    // Any factor of d_inf_full coprime to u is a unit in Fq[u]_{(u)} and leaves
    // the local lattice I_inf(G) unchanged.
    let s_inf = poly_prime_valuation(&d_inf_full, &u_poly)?;
    debug_assert!(s_inf >= 0);

    // Express B(x) in Y-basis with u = 1/x:
    // B_{i, j}(x) = sum_m c_{i,j,m} * x^{s_inf - j * k_inf - m}.
    // Multiply by x^L so B_poly(x) = x^L * B(x) lies in Fq[x]^{n x n}.
    let mut max_neg_exp = 0_i64;
    for i in 0..n {
        for j in 0..n {
            if let Some(entry) = b_z.entry(i, j)
                && let Some(deg) = entry.degree()
            {
                let jk = to_i64_checked(
                    checked_mul(j, k_inf, "infinite degree shift")?,
                    "infinite shift i64",
                )?;
                let deg_i64 = to_i64_checked(deg, "infinite entry degree")?;
                let neg = deg_i64 + jk - s_inf;
                if neg > max_neg_exp {
                    max_neg_exp = neg;
                }
            }
        }
    }
    let l_shift = to_usize_checked(max_neg_exp, "infinite Laurent shift")?;
    let l_shift_i64 = max_neg_exp;

    let mut b_poly_entries = try_reserve_vec(checked_mul(n, n, "B_poly entries")?, "B_poly")?;
    for i in 0..n {
        for j in 0..n {
            let entry = b_z.entry(i, j).cloned().unwrap_or_else(Polynomial::zero);
            if entry.is_zero() {
                b_poly_entries.push(Polynomial::zero());
                continue;
            }
            let jk = i64::try_from(j * k_inf).expect("already checked");
            let deg = entry.degree().unwrap_or(0);
            let max_exp = to_usize_checked(s_inf - jk + l_shift_i64, "B_poly exponent")?;
            let mut coeffs = vec![Elem::<F>::ZERO; max_exp + 1];
            for m in 0..=deg {
                let c = entry.coefficient(m);
                if !c.is_zero() {
                    let exp =
                        usize::try_from(s_inf - jk - i64::try_from(m).unwrap_or(0) + l_shift_i64)
                            .expect("shift guarantees nonnegative exponent");
                    coeffs[exp] = c;
                }
            }
            b_poly_entries.push(Polynomial::from_coefficients(&coeffs)?);
        }
    }
    let b_poly = PolynomialMatrix::from_entries(n, n, b_poly_entries)?;

    // 3. Invert B_poly over Fq(x): B_poly^{-1} = (1 / delta_b) * Q_b
    //    => B^{-1} = (x^{l_shift} / delta_b) * Q_b.
    let (delta_b, q_b) = invert_poly_matrix_bareiss(&b_poly)?.ok_or(Error::GeometryOverflow {
        resource: "singular infinite lattice basis",
    })?;

    // 4. Form M = x^{l_shift} * A_raw * Q_b and delta = d_fin * delta_b; cancel gcd.
    let mut prod = PolynomialMatrix::zeros(n, n)?;
    a_raw.mul_into(&q_b, &mut prod)?;
    let mut delta = d_fin.multiply(&delta_b)?;

    let mut m_entries = try_reserve_vec(checked_mul(n, n, "Hess transition matrix")?, "Hess M")?;
    for i in 0..n {
        for j in 0..n {
            let entry = prod.entry(i, j).cloned().unwrap_or_else(Polynomial::zero);
            m_entries.push(if entry.is_zero() || l_shift == 0 {
                entry
            } else {
                entry.shifted(l_shift)?
            });
        }
    }

    // Cancel common gcd(delta, M) to keep Hess matrix degrees minimal.
    let mut g = delta.clone();
    for p in &m_entries {
        if !p.is_zero() {
            g = g.gcd(p)?;
            if g.degree().is_none_or(|d| d == 0) {
                break;
            }
        }
    }
    if g.degree().is_some_and(|d| d > 0) {
        delta = divide_exact_checked(&delta, &g, "Hess delta gcd")?;
        for p in &mut m_entries {
            if !p.is_zero() {
                *p = divide_exact_checked(p, &g, "Hess entry gcd")?;
            }
        }
    }
    let mut m_mat = PolynomialMatrix::from_entries(n, n, m_entries)?;

    // 5. Tracked weak-Popov reduction: U * M = R' under zero shifts.
    let zeros = vec![0_usize; n];
    let u_mat = m_mat.reduce_weak_popov_tracked(&zeros)?;
    let r_degs_opt = m_mat.shifted_row_degrees(&zeros)?;
    let deg_delta = to_i64_checked(delta.degree().unwrap_or(0), "Hess delta degree")?;

    let mut row_degrees = try_reserve_vec(n, "Hess row degrees")?;
    let mut total_dim = 0_usize;
    for r_opt in r_degs_opt {
        let rdeg = r_opt.ok_or(Error::GeometryOverflow {
            resource: "singular Hess reduced row",
        })?;
        let r_i = to_i64_checked(rdeg, "Hess row degree")? - deg_delta;
        if r_i <= 0 {
            let count = to_usize_checked(1_i64 - r_i, "Hess dimension")?;
            total_dim = checked_add(total_dim, count, "Hess basis dimension")?;
        }
        row_degrees.push(r_i);
    }
    limits.check_divisor_degree(total_dim)?;

    // 6. Extract basis { x^j * (U * A_raw)_i / d_fin : r_i <= 0, 0 <= j <= -r_i }.
    let mut ua = PolynomialMatrix::zeros(n, n)?;
    u_mat.mul_into(&a_raw, &mut ua)?;

    let mut basis_y = try_reserve_vec(total_dim, "Hess basis vectors")?;
    for (i, &r_i) in row_degrees.iter().enumerate() {
        if r_i > 0 {
            continue;
        }
        let max_j = usize::try_from(-r_i).expect("r_i <= 0");
        let base_row = matrix_row_vec(&ua, i);
        for j in 0..=max_j {
            let mut shifted_row = try_reserve_vec(n, "Hess basis row")?;
            for poly in &base_row {
                if poly.is_zero() || j == 0 {
                    shifted_row.push(poly.clone());
                } else {
                    shifted_row.push(poly.shifted(j)?);
                }
            }
            let reduced = reduce_poly_vec_fraction(shifted_row, d_fin.clone())?;
            basis_y.push(reduced);
        }
    }

    Ok(HessResult {
        row_degrees,
        basis_y,
    })
}

/// Certify irreducibility and exact full constant field `Fq` via
/// `L_A(0) = O_A ∩ O_{A, inf}` and compute the exact genus `g = 1 - n + sum r_i`.
///
/// - If `dim L_A(0) > 1`, computes `s = dim ker(Frob_Q - I)` on `L_A(0)`:
///   - `s > 1` => `Err(Error::Reducible)`;
///   - `s == 1` => `Err(Error::ConstantFieldExtension { degree: dim })`.
/// - If `dim L_A(0) == 1`, returns the exact genus `g`.
pub(crate) fn certify_constants_and_genus<F: FieldBuffer>(
    fin_order: &Order<F>,
    inf_order: &Order<F>,
    k_inf: usize,
    limits: Limits,
) -> Result<usize, Error> {
    let unit_fin = fin_order.unit_ideal()?;
    let unit_inf = inf_order.unit_ideal()?;
    let hess = hess_intersect(fin_order, inf_order, k_inf, &unit_fin, &unit_inf, limits)?;
    let d0 = hess.basis_y.len();
    debug_assert!(d0 >= 1, "1 always lies in O_A intersect O_{{A, inf}}");

    if d0 > 1 {
        let s = split_count_in_constants_algebra(fin_order, &hess.basis_y)?;
        if s > 1 {
            return Err(Error::Reducible);
        }
        return Err(Error::ConstantFieldExtension { degree: d0 });
    }

    let n = to_i64_checked(fin_order.degree(), "genus extension degree")?;
    let sum_r: i64 = hess.row_degrees.iter().copied().sum();
    let g_i64 = 1_i64 - n + sum_r;
    if g_i64 < 0 {
        return Err(Error::Reducible);
    }
    let genus = to_usize_checked(g_i64, "genus")?;
    limits.check_genus(genus)?;
    Ok(genus)
}

/// Build the finite `Fq`-algebra `L_A(0)` (dimension `d0`) and return
/// `s = dim ker(Frob_Q - I)` to distinguish reducible algebras (`s > 1`) from
/// proper constant-field extensions (`s == 1`).
type PolyVecFrac<F> = (Vec<Polynomial<F>>, Polynomial<F>);
type FlagCanonicalResult<F> = (Vec<Vec<RationalFunction<F>>>, Vec<i64>, Vec<Vec<Elem<F>>>);

#[allow(clippy::too_many_lines)]
fn split_count_in_constants_algebra<F: FieldBuffer>(
    fin_order: &Order<F>,
    basis_y: &[PolyVecFrac<F>],
) -> Result<usize, Error> {
    let d0 = basis_y.len();
    let n = fin_order.degree();

    // Compute common denominator across basis_y and all pairwise products.
    let mut products_y: Vec<Vec<PolyVecFrac<F>>> =
        try_reserve_vec(d0, "constants algebra products")?;
    let mut lcm_den = Polynomial::one()?;
    for (_, den) in basis_y {
        lcm_den = poly_lcm(&lcm_den, den)?;
    }
    for (num_a, den_a) in basis_y {
        let mut row = try_reserve_vec(d0, "constants product row")?;
        for (num_b, den_b) in basis_y {
            let p_num = fin_order.eq.mul_elements(num_a, num_b)?;
            let p_den = den_a.multiply(den_b)?;
            let (rn, rd) = reduce_poly_vec_fraction(p_num, p_den)?;
            lcm_den = poly_lcm(&lcm_den, &rd)?;
            row.push((rn, rd));
        }
        products_y.push(row);
    }

    // Clear all basis vectors and products over lcm_den; find max x-degree.
    let clear = |num: &[Polynomial<F>], den: &Polynomial<F>| -> Result<Vec<Polynomial<F>>, Error> {
        let factor = divide_exact_checked(&lcm_den, den, "constants lcm factor")?;
        let mut out = try_reserve_vec(n, "cleared y vector")?;
        for p in num {
            out.push(p.multiply(&factor)?);
        }
        Ok(out)
    };

    let mut cleared_basis = try_reserve_vec(d0, "cleared constants basis")?;
    let mut max_deg = 0_usize;
    for (num, den) in basis_y {
        let cb = clear(num, den)?;
        for p in &cb {
            if let Some(d) = p.degree() {
                max_deg = max_deg.max(d);
            }
        }
        cleared_basis.push(cb);
    }

    let mut cleared_one = vec![Polynomial::zero(); n];
    cleared_one[0].clone_from(&lcm_den);
    if let Some(d) = lcm_den.degree() {
        max_deg = max_deg.max(d);
    }

    let mut cleared_prods = try_reserve_vec(d0, "cleared constants prods")?;
    for row in &products_y {
        let mut crow = try_reserve_vec(d0, "cleared prod row")?;
        for (num, den) in row {
            let cp = clear(num, den)?;
            for p in &cp {
                if let Some(d) = p.degree() {
                    max_deg = max_deg.max(d);
                }
            }
            crow.push(cp);
        }
        cleared_prods.push(crow);
    }

    let width = checked_mul(n, max_deg + 1, "constants ambient width")?;
    let flatten = |v: &[Polynomial<F>]| -> Vec<Elem<F>> {
        let mut out = vec![Elem::<F>::ZERO; width];
        for (j, poly) in v.iter().enumerate() {
            let base = j * (max_deg + 1);
            if let Some(deg) = poly.degree() {
                for d in 0..=deg {
                    out[base + d] = poly.coefficient(d);
                }
            }
        }
        out
    };

    // Matrix whose columns are the flattened basis vectors of L_A(0).
    let mut basis_mat = Matrix::<F>::zeros(width, d0)?;
    for (col, cb) in cleared_basis.iter().enumerate() {
        let flat = flatten(cb);
        for (r, &v) in flat.iter().enumerate() {
            if !v.is_zero() {
                basis_mat.set(r, col, v);
            }
        }
    }

    let one_coords = solve_linear(basis_mat.clone(), &flatten(&cleared_one))?.ok_or(
        Error::GeometryOverflow {
            resource: "constants unit representation",
        },
    )?;

    let mut mul_prods = try_reserve_vec(d0, "constants algebra table")?;
    for row in &cleared_prods {
        let mut mrow = try_reserve_vec(d0, "constants table row")?;
        for cp in row {
            let coords =
                solve_linear(basis_mat.clone(), &flatten(cp))?.ok_or(Error::GeometryOverflow {
                    resource: "constants product closure",
                })?;
            mrow.push(coords);
        }
        mul_prods.push(mrow);
    }

    let alg = FiniteAlgebra::from_products(d0, one_coords, &mul_prods)?;
    let mut frob_minus_i = alg.frobenius_matrix()?;
    for i in 0..d0 {
        let v = frob_minus_i.get(i, i).sub(Elem::<F>::ONE);
        frob_minus_i.set(i, i, v);
    }
    let ker = right_kernel_vecs(frob_minus_i)?;
    Ok(ker.len())
}

/// Least common multiple of two nonzero univariate polynomials (monic output).
pub(crate) fn poly_lcm<F: FieldBuffer>(
    a: &Polynomial<F>,
    b: &Polynomial<F>,
) -> Result<Polynomial<F>, Error> {
    if a.is_zero() || b.is_zero() {
        return Ok(Polynomial::zero());
    }
    let g = a.gcd(b)?;
    let q = divide_exact_checked(a, &g, "polynomial lcm")?;
    let mut out = q.multiply(b)?;
    if let Some(lc) = out.leading_coefficient()
        && !lc.is_one()
    {
        out.scale_assign(lc.inv());
    }
    Ok(out)
}

/// Build a fractional ideal `prod_i P_i^{-n_i}` for a list of `(PrimeIdealData, n_i)`
/// entries belonging to the same `Order<F>`, factoring out common `p(t)` powers
/// when every place above a prime shares a shift (especially single-place fibres
/// such as `P_inf`).
pub(crate) fn build_divisor_ideal<F: FieldBuffer>(
    order: &Order<F>,
    entries: &[(&crate::order::PrimeIdealData<F>, i64, bool)],
) -> Result<FractionalIdeal<F>, Error> {
    // Each entry is (prime_data, coeff n_P in divisor G, is_sole_place_above_base_prime).
    let mut ideal = order.unit_ideal()?;
    for &(pdata, n_p, is_sole) in entries {
        if n_p == 0 {
            continue;
        }
        // We need P^{-n_p}.
        let mut rem_exp = -n_p;
        if is_sole {
            let e = to_i64_checked(pdata.ramification_index, "ramification exponent")?;
            // Since P^e = p * O, P^{q*e + r} = p^q * P^r.
            let q = crate::geometry::div_floor_i64(rem_exp, e);
            rem_exp -= q * e;
            if q != 0 {
                ideal = order.scale_ideal_by_poly_power(&ideal, &pdata.base_prime, q)?;
            }
        }
        if rem_exp > 0 {
            let p_id = order.prime_ideal(pdata)?;
            let pow = order.pow_ideal(&p_id, rem_exp.unsigned_abs())?;
            ideal = order.mul_ideals(&ideal, &pow)?;
        } else if rem_exp < 0 {
            let inv_id = order.inverse_prime_ideal(pdata)?;
            let pow = order.pow_ideal(&inv_id, rem_exp.unsigned_abs())?;
            ideal = order.mul_ideals(&ideal, &pow)?;
        }
    }
    Ok(ideal)
}

/// Presentation-ambient flag RREF canonicalization (`X7`).
///
/// Given:
/// - `raw_ambient`: `ell` basis elements, each as a length-`ambient_dim` vector
///   of `RationalFunction<F>` in the user presentation's own coordinates
///   (`1` for rational, `y^j` for simple, mixed-radix products for towers),
/// - `valuation_and_leading`: oracle returning `Ok(Some((v, lead_vec)))` for a
///   nonzero combination of raw basis vectors (where `v = v_{P^*}(z)` and
///   `lead_vec` is the length-`deg(P^*)` `Fq`-coordinate vector of the leading
///   coefficient in `kappa(P^*)` relative to a fixed uniformizer `t_{P^*}`),
///   or `Ok(None)` if zero.
///
/// Returns `(canonical_ambient_basis, pole_orders, raw_to_canonical_coeffs)`
/// where:
/// - `canonical_ambient_basis` has `ell` canonically normalized ambient vectors
///   in ascending pole-order flag RREF over the intrinsic monic subspace
///   denominator `D_{L(G)}(x)`,
/// - `pole_orders[m] = -v_{P^*}(canonical_basis[m])`,
/// - `raw_to_canonical_coeffs[m]` expresses `canonical_basis[m]` as a linear
///   combination of `raw_ambient` (useful for rebuilding presentation handles).
#[allow(clippy::too_many_lines)]
pub(crate) fn canonicalize_ambient_flag<F, EvalFn>(
    raw_ambient: &[Vec<RationalFunction<F>>],
    place_degree: usize,
    mut eval_val_and_lead: EvalFn,
) -> Result<FlagCanonicalResult<F>, Error>
where
    F: FieldBuffer,
    EvalFn: FnMut(&[Elem<F>]) -> Result<Option<(i64, Vec<Elem<F>>)>, Error>,
{
    let ell = raw_ambient.len();
    if ell == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let ambient_dim = raw_ambient[0].len();

    // 1. Compute valuation-adapted flag basis by eliminating linear dependencies
    //    among leading residues at P^* in kappa(P^*).
    let mut comb_basis: Vec<Vec<Elem<F>>> = try_reserve_vec(ell, "flag basis combos")?;
    let mut vals: Vec<i64> = try_reserve_vec(ell, "flag valuations")?;
    let mut leads: Vec<Vec<Elem<F>>> = try_reserve_vec(ell, "flag leading residues")?;
    for i in 0..ell {
        let mut ei = vec![Elem::<F>::ZERO; ell];
        ei[i] = Elem::<F>::ONE;
        let (v, lead) = eval_val_and_lead(&ei)?.ok_or(Error::GeometryOverflow {
            resource: "zero vector in Riemann-Roch basis",
        })?;
        comb_basis.push(ei);
        vals.push(v);
        leads.push(lead);
    }

    loop {
        // Group indices by identical valuation `v` and check Fq-linear
        // independence of leading residues in kappa(P^*) ~= Fq^{place_degree}.
        let mut distinct_vals = vals.clone();
        distinct_vals.sort_unstable();
        distinct_vals.dedup();

        let mut improved = false;
        for v in distinct_vals {
            let group: Vec<usize> = vals
                .iter()
                .enumerate()
                .filter_map(|(idx, &vi)| (vi == v).then_some(idx))
                .collect();
            if group.len() <= 1 {
                continue;
            }
            let mut mat = Matrix::<F>::zeros(place_degree, group.len())?;
            for (col, &idx) in group.iter().enumerate() {
                for (r, &c) in leads[idx].iter().enumerate() {
                    if !c.is_zero() {
                        mat.set(r, col, c);
                    }
                }
            }
            let ker = right_kernel_vecs(mat)?;
            if ker.is_empty() {
                continue;
            }
            // Replace the last participating basis element in `group` with the
            // nontrivial linear combination that cancels the leading residue.
            let rel = &ker[0];
            let target_pos = rel
                .iter()
                .rposition(|c| !c.is_zero())
                .expect("kernel vector is nonzero");
            let target_idx = group[target_pos];
            let mut new_comb = vec![Elem::<F>::ZERO; ell];
            for (pos, &coeff) in rel.iter().enumerate() {
                if coeff.is_zero() {
                    continue;
                }
                let src = &comb_basis[group[pos]];
                for (dst, &sv) in new_comb.iter_mut().zip(src.iter()) {
                    if !sv.is_zero() {
                        *dst = dst.add(coeff.mul(sv));
                    }
                }
            }
            let (new_v, new_lead) =
                eval_val_and_lead(&new_comb)?.ok_or(Error::GeometryOverflow {
                    resource: "linearly dependent Riemann-Roch basis",
                })?;
            debug_assert!(
                new_v > v,
                "cancelling leading residue must strictly raise valuation"
            );
            comb_basis[target_idx] = new_comb;
            vals[target_idx] = new_v;
            leads[target_idx] = new_lead;
            improved = true;
            break;
        }
        if !improved {
            break;
        }
    }

    // 2. Compute the intrinsic monic subspace denominator D_{L(G)}(x) from the
    //    spanning basis (lcm of all reduced denominators across raw_ambient).
    let mut sub_den = Polynomial::one()?;
    for vec_rf in raw_ambient {
        for rf in vec_rf {
            sub_den = poly_lcm(&sub_den, rf.denominator())?;
        }
    }

    // Clear every raw_ambient element over sub_den and determine max x-degree.
    let mut cleared_raw: Vec<Vec<Polynomial<F>>> = try_reserve_vec(ell, "cleared raw ambient")?;
    let mut max_x_deg = 0_usize;
    for vec_rf in raw_ambient {
        let mut row = try_reserve_vec(ambient_dim, "cleared raw row")?;
        for rf in vec_rf {
            if rf.is_zero() {
                row.push(Polynomial::zero());
            } else {
                let mult = divide_exact_checked(
                    &sub_den,
                    rf.denominator(),
                    "subspace denominator division",
                )?;
                let cleared = rf.numerator().multiply(&mult)?;
                if let Some(d) = cleared.degree() {
                    max_x_deg = max_x_deg.max(d);
                }
                row.push(cleared);
            }
        }
        cleared_raw.push(row);
    }

    let deg_stride = max_x_deg + 1;
    let flat_width = checked_mul(ambient_dim, deg_stride, "ambient flag width")?;
    let flatten_raw = |raw_idx: usize| -> Vec<Elem<F>> {
        let mut out = vec![Elem::<F>::ZERO; flat_width];
        for (j, poly) in cleared_raw[raw_idx].iter().enumerate() {
            let base = j * deg_stride;
            if let Some(deg) = poly.degree() {
                for d in 0..=deg {
                    out[base + d] = poly.coefficient(d);
                }
            }
        }
        out
    };
    let flat_raw: Vec<Vec<Elem<F>>> = (0..ell).map(flatten_raw).collect();

    let combine_flat = |coeffs: &[Elem<F>]| -> Vec<Elem<F>> {
        let mut out = vec![Elem::<F>::ZERO; flat_width];
        for (idx, &c) in coeffs.iter().enumerate() {
            if c.is_zero() {
                continue;
            }
            for (dst, &fv) in out.iter_mut().zip(flat_raw[idx].iter()) {
                if !fv.is_zero() {
                    *dst = dst.add(c.mul(fv));
                }
            }
        }
        out
    };

    // 3. Group adapted basis by ascending pole order gamma = -v_{P^*}.
    let mut pole_levels: Vec<i64> = vals.iter().map(|&v| -v).collect();
    pole_levels.sort_unstable();
    pole_levels.dedup();

    let mut accepted_flat: Vec<Vec<Elem<F>>> = try_reserve_vec(ell, "accepted ambient rows")?;
    let mut accepted_comb: Vec<Vec<Elem<F>>> = try_reserve_vec(ell, "accepted combo rows")?;
    let mut accepted_pivots: Vec<usize> = try_reserve_vec(ell, "accepted pivot cols")?;
    let mut accepted_poles: Vec<i64> = try_reserve_vec(ell, "accepted pole orders")?;

    for gamma in pole_levels {
        let group: Vec<usize> = vals
            .iter()
            .enumerate()
            .filter_map(|(idx, &v)| (-v == gamma).then_some(idx))
            .collect();

        // Eliminate all previously accepted pivot columns from each vector in group.
        // We carry [flat_vector | comb_vector] together so every row operation
        // tracks the exact linear combination of raw_ambient!
        let mut reduced_flats: Vec<Vec<Elem<F>>> = try_reserve_vec(group.len(), "group flats")?;
        let mut reduced_combs: Vec<Vec<Elem<F>>> = try_reserve_vec(group.len(), "group combs")?;
        for &idx in &group {
            let mut fvec = combine_flat(&comb_basis[idx]);
            let mut cvec = comb_basis[idx].clone();
            for (prev_idx, &piv_col) in accepted_pivots.iter().enumerate() {
                let factor = fvec[piv_col];
                if factor.is_zero() {
                    continue;
                }
                for (dst, &pv) in fvec.iter_mut().zip(accepted_flat[prev_idx].iter()) {
                    if !pv.is_zero() {
                        *dst = dst.sub(factor.mul(pv));
                    }
                }
                for (dst, &pc) in cvec.iter_mut().zip(accepted_comb[prev_idx].iter()) {
                    if !pc.is_zero() {
                        *dst = dst.sub(factor.mul(pc));
                    }
                }
            }
            reduced_flats.push(fvec);
            reduced_combs.push(cvec);
        }

        // Fast path for a 1-vector group: normalize directly by its leading
        // nonzero entry without allocating a Matrix or calling Ple::decompose.
        if group.len() == 1 {
            let mut fv = reduced_flats.pop().expect("len 1");
            let mut cv = reduced_combs.pop().expect("len 1");
            let piv = fv
                .iter()
                .position(|v| !v.is_zero())
                .ok_or(Error::GeometryOverflow {
                    resource: "linearly dependent Riemann-Roch basis",
                })?;
            let inv = fv[piv].inv();
            if !inv.is_one() {
                for x in &mut fv[piv..] {
                    if !x.is_zero() {
                        *x = x.mul(inv);
                    }
                }
                for c in &mut cv {
                    if !c.is_zero() {
                        *c = c.mul(inv);
                    }
                }
            }
            accepted_flat.push(fv);
            accepted_comb.push(cv);
            accepted_pivots.push(piv);
            accepted_poles.push(gamma);
            continue;
        }

        // Canonical RREF of the group's reduced ambient vectors.
        let (group_rref, group_pivs) = rref_rows(&reduced_flats, flat_width)?;
        debug_assert_eq!(group_rref.len(), group.len());

        // Solve for each canonical RREF row as a combination of reduced_flats
        // reusing a single PLE factorization of reduced_flats^T.
        let g_len = group.len();
        let mut src_mat = Matrix::<F>::zeros(flat_width, g_len)?;
        for (col, fv) in reduced_flats.iter().enumerate() {
            for (r, &v) in fv.iter().enumerate() {
                if !v.is_zero() {
                    src_mat.set(r, col, v);
                }
            }
        }
        let src_ple = Ple::decompose(src_mat);
        let mut scratch = SolveScratch::<F>::new();

        for (r_idx, rref_flat) in group_rref.into_iter().enumerate() {
            let weights = solve_with_ple(&src_ple, &rref_flat, &mut scratch)?.ok_or(
                Error::GeometryOverflow {
                    resource: "group RREF back-transform",
                },
            )?;
            let mut final_comb = vec![Elem::<F>::ZERO; ell];
            for (src_pos, &w) in weights.iter().enumerate() {
                if w.is_zero() {
                    continue;
                }
                for (dst, &cv) in final_comb.iter_mut().zip(reduced_combs[src_pos].iter()) {
                    if !cv.is_zero() {
                        *dst = dst.add(w.mul(cv));
                    }
                }
            }
            accepted_flat.push(rref_flat);
            accepted_comb.push(final_comb);
            accepted_pivots.push(group_pivs[r_idx]);
            accepted_poles.push(gamma);
        }
    }

    // Reconstruct canonical RationalFunction vectors from accepted_flat / sub_den.
    let mut canonical_ambient = try_reserve_vec(ell, "canonical ambient basis")?;
    for fvec in &accepted_flat {
        let mut rf_vec = try_reserve_vec(ambient_dim, "canonical ambient vector")?;
        for j in 0..ambient_dim {
            let slice = &fvec[j * deg_stride..(j + 1) * deg_stride];
            let num = Polynomial::from_coefficients(slice)?;
            rf_vec.push(RationalFunction::new(num, sub_den.clone())?);
        }
        canonical_ambient.push(rf_vec);
    }

    Ok((canonical_ambient, accepted_poles, accepted_comb))
}
