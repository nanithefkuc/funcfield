//! Finite-dimensional commutative `k`-algebra operations over `gfm` and
//! `poly-ring`: Frobenius-power nilradicals (wild-characteristic-exact),
//! Berlekamp idempotent splitting, minimal polynomials, and canonical RREF.

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, Field, FieldBuffer, FieldElem};
use gfm::dense::{Matrix, Ple, SolveScratch};
use poly_ring::poly::{ModulusPlan, Polynomial};
use poly_ring::roots::base_field_roots;

use crate::error::Error;
use crate::geometry::{checked_mul, try_reserve_vec};

/// Build a `gfm::dense::Matrix<F>` from row-major element slices.
pub(crate) fn matrix_from_rows<F: FieldBuffer>(
    rows: &[Vec<Elem<F>>],
    cols: usize,
) -> Result<Matrix<F>, Error> {
    let r = rows.len();
    let mut m = Matrix::<F>::zeros(r, cols)?;
    for (i, row) in rows.iter().enumerate() {
        debug_assert_eq!(row.len(), cols);
        for (j, &val) in row.iter().enumerate() {
            if !val.is_zero() {
                m.set(i, j, val);
            }
        }
    }
    Ok(m)
}

/// Extract the right kernel `A * x = 0` as a list of basis vectors (length `cols`).
///
/// Handles `rows == 0` (full space `k^cols`) and `cols == 0` (empty basis)
/// explicitly before calling `gfm::dense::Ple`.
pub(crate) fn right_kernel_vecs<F: FieldBuffer>(
    matrix: Matrix<F>,
) -> Result<Vec<Vec<Elem<F>>>, Error> {
    let rows = matrix.rows();
    let cols = matrix.cols();
    if cols == 0 {
        return Ok(Vec::new());
    }
    if rows == 0 {
        let mut basis = try_reserve_vec(cols, "identity kernel basis")?;
        for i in 0..cols {
            let mut v = vec![Elem::<F>::ZERO; cols];
            v[i] = Elem::<F>::ONE;
            basis.push(v);
        }
        return Ok(basis);
    }
    let ple = Ple::decompose(matrix);
    let rank = ple.rank();
    let nullity = cols - rank;
    if nullity == 0 {
        return Ok(Vec::new());
    }
    let mut ker = Matrix::<F>::zeros(cols, nullity)?;
    ple.right_kernel_into(&mut ker);
    let mut out = try_reserve_vec(nullity, "right kernel vectors")?;
    for c in 0..nullity {
        let mut v = try_reserve_vec(cols, "kernel vector")?;
        for r in 0..cols {
            v.push(ker.get(r, c));
        }
        out.push(v);
    }
    Ok(out)
}

type RrefRows<F> = (Vec<Vec<Elem<F>>>, Vec<usize>);
type QuotientAlgebra<F> = (FiniteAlgebra<F>, Matrix<F>, Vec<Vec<Elem<F>>>);

/// Compute the canonical RREF of row vectors in original column order,
/// returning `(nonzero_rref_rows, pivot_columns)`.
pub(crate) fn rref_rows<F: FieldBuffer>(
    rows: &[Vec<Elem<F>>],
    cols: usize,
) -> Result<RrefRows<F>, Error> {
    if rows.is_empty() || cols == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if rows.len() == 1 {
        let Some(piv) = rows[0].iter().position(|v| !v.is_zero()) else {
            return Ok((Vec::new(), Vec::new()));
        };
        let inv = rows[0][piv].inv();
        let mut row = rows[0].clone();
        if !inv.is_one() {
            for x in &mut row[piv..] {
                if !x.is_zero() {
                    *x = x.mul(inv);
                }
            }
        }
        return Ok((vec![row], vec![piv]));
    }
    let m = matrix_from_rows(rows, cols)?;
    let ple = Ple::decompose(m);
    let rank = ple.rank();
    if rank == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut out_mat = Matrix::<F>::zeros(rows.len(), cols)?;
    ple.rref_into(&mut out_mat);
    let mut rref = try_reserve_vec(rank, "rref rows")?;
    let mut pivots = try_reserve_vec(rank, "rref pivots")?;
    for r in 0..rank {
        let mut row = try_reserve_vec(cols, "rref row")?;
        let mut piv = None;
        for c in 0..cols {
            let val = out_mat.get(r, c);
            if piv.is_none() && !val.is_zero() {
                piv = Some(c);
            }
            row.push(val);
        }
        if let Some(p) = piv {
            pivots.push(p);
            rref.push(row);
        }
    }
    Ok((rref, pivots))
}

/// Solve `A * x = b` over `F` using a precomputed [`Ple`] decomposition,
/// returning `Ok(None)` when inconsistent.
pub(crate) fn solve_with_ple<F: FieldBuffer>(
    ple: &Ple<F>,
    rhs: &[Elem<F>],
    scratch: &mut SolveScratch<F>,
) -> Result<Option<Vec<Elem<F>>>, Error> {
    let rows = ple.rows();
    let cols = ple.cols();
    debug_assert_eq!(rhs.len(), rows);
    if rows == 0 {
        return Ok(Some(vec![Elem::<F>::ZERO; cols]));
    }
    if cols == 0 {
        return if rhs.iter().all(|v| v.is_zero()) {
            Ok(Some(Vec::new()))
        } else {
            Ok(None)
        };
    }
    let mut rhs_mat = Matrix::<F>::zeros(rows, 1)?;
    for (r, &v) in rhs.iter().enumerate() {
        if !v.is_zero() {
            rhs_mat.set(r, 0, v);
        }
    }
    let mut sol = Matrix::<F>::zeros(cols, 1)?;
    match ple.solve_into(&rhs_mat, &mut sol, scratch) {
        Ok(()) => {
            let mut out = try_reserve_vec(cols, "linear solution")?;
            for r in 0..cols {
                out.push(sol.get(r, 0));
            }
            Ok(Some(out))
        }
        Err(_) => Ok(None),
    }
}

/// Solve `A * x = b` over `F`, returning `Ok(None)` when inconsistent.
pub(crate) fn solve_linear<F: FieldBuffer>(
    matrix: Matrix<F>,
    rhs: &[Elem<F>],
) -> Result<Option<Vec<Elem<F>>>, Error> {
    let rows = matrix.rows();
    let cols = matrix.cols();
    debug_assert_eq!(rhs.len(), rows);
    if rows == 0 {
        return Ok(Some(vec![Elem::<F>::ZERO; cols]));
    }
    if cols == 0 {
        return if rhs.iter().all(|v| v.is_zero()) {
            Ok(Some(Vec::new()))
        } else {
            Ok(None)
        };
    }
    let ple = Ple::decompose(matrix);
    let mut scratch = SolveScratch::<F>::new();
    solve_with_ple(&ple, rhs, &mut scratch)
}

/// Invert a nonsingular square `n x n` matrix over `F`, returning `Ok(None)`
/// if singular.
pub(crate) fn invert_square<F: FieldBuffer>(matrix: Matrix<F>) -> Result<Option<Matrix<F>>, Error> {
    let n = matrix.rows();
    debug_assert_eq!(n, matrix.cols());
    if n == 0 {
        return Ok(Some(matrix));
    }
    let ple = Ple::decompose(matrix);
    if ple.rank() < n {
        return Ok(None);
    }
    let mut inv = Matrix::<F>::zeros(n, n)?;
    match ple.inverse_into(&mut inv) {
        Ok(()) => Ok(Some(inv)),
        Err(_) => Ok(None),
    }
}

/// Multiply two square matrices `a * b` over `F`.
pub(crate) fn mat_mul<F: FieldBuffer>(a: &Matrix<F>, b: &Matrix<F>) -> Result<Matrix<F>, Error> {
    debug_assert_eq!(a.cols(), b.rows());
    let mut out = Matrix::<F>::zeros(a.rows(), b.cols())?;
    if a.rows() == 0 || a.cols() == 0 || b.cols() == 0 {
        return Ok(out);
    }
    gfm::dense::mul_into(&mut out, a, b);
    Ok(out)
}

/// Compute `a^exp` for a square `n x n` matrix over `F`.
pub(crate) fn mat_pow<F: FieldBuffer>(a: &Matrix<F>, mut exp: u32) -> Result<Matrix<F>, Error> {
    let n = a.rows();
    debug_assert_eq!(n, a.cols());
    let mut acc = Matrix::<F>::identity(n)?;
    if exp == 0 {
        return Ok(acc);
    }
    let mut base = a.clone();
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mat_mul(&acc, &base)?;
        }
        exp >>= 1;
        if exp > 0 {
            base = mat_mul(&base, &base)?;
        }
    }
    Ok(acc)
}

/// A finite-dimensional commutative associative unital `k`-algebra represented by
/// its multiplication tables on a `k`-basis `e_0, ..., e_{dim - 1}`.
///
/// Entry `mul_tables[i][j * dim + r]` stores the `e_r`-coordinate of `e_i * e_j`.
#[derive(Clone, Debug)]
pub(crate) struct FiniteAlgebra<F: FieldBuffer> {
    dim: usize,
    one: Vec<Elem<F>>,
    /// For each basis element `i`, `mul_tables[i]` has `dim * dim` entries:
    /// column `j` is the product `e_i * e_j`.
    mul_tables: Vec<Vec<Elem<F>>>,
}

/// One simple field factor `L_r = k[T] / (modulus)` of a finite commutative
/// `k`-algebra `B` modulo its nilradical.
#[derive(Clone, Debug)]
pub(crate) struct FieldFactor<F: FieldBuffer> {
    /// Residue degree `f = [L_r : k]`.
    pub(crate) degree: usize,
    /// Monic irreducible polynomial `h(T)` of degree `f` presenting `L_r`.
    pub(crate) modulus: Polynomial<F>,
    /// Prepared modular arithmetic plan for `h(T)`.
    #[allow(dead_code)]
    pub(crate) plan: ModulusPlan<F>,
    /// Surjective `k`-algebra homomorphism `B -> L_r` as an `f x dim(B)` matrix
    /// (column `j` is the image of basis vector `e_j` in `1, T, ..., T^{f-1}`).
    pub(crate) reduction_map: Matrix<F>,
    /// Basis vectors (in `B`) of the maximal ideal `m_r = ker(B -> L_r)`.
    pub(crate) maximal_ideal_basis: Vec<Vec<Elem<F>>>,
    /// Canonical RREF key of `maximal_ideal_basis` for deterministic tie-breaking.
    pub(crate) rref_key: Vec<u128>,
}

impl<F: FieldBuffer> FiniteAlgebra<F> {
    /// Construct a finite `k`-algebra from its basis dimension, unit vector
    /// `one`, and basis product vectors `products[i][j] = e_i * e_j`.
    pub(crate) fn from_products(
        dim: usize,
        one: Vec<Elem<F>>,
        products: &[Vec<Vec<Elem<F>>>],
    ) -> Result<Self, Error> {
        debug_assert_eq!(one.len(), dim);
        debug_assert_eq!(products.len(), dim);
        let mut mul_tables = try_reserve_vec(dim, "finite algebra multiplication tables")?;
        let sq = checked_mul(dim, dim, "finite algebra table entries")?;
        for row_prods in products {
            debug_assert_eq!(row_prods.len(), dim);
            let mut tbl = vec![Elem::<F>::ZERO; sq];
            for (j, prod) in row_prods.iter().enumerate() {
                debug_assert_eq!(prod.len(), dim);
                for (r, &c) in prod.iter().enumerate() {
                    tbl[j * dim + r] = c;
                }
            }
            mul_tables.push(tbl);
        }
        Ok(Self {
            dim,
            one,
            mul_tables,
        })
    }

    pub(crate) const fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn one(&self) -> &[Elem<F>] {
        &self.one
    }

    /// Multiply two elements `a` and `b` of this algebra.
    pub(crate) fn mul_vec(&self, a: &[Elem<F>], b: &[Elem<F>]) -> Vec<Elem<F>> {
        let d = self.dim;
        let mut out = vec![Elem::<F>::ZERO; d];
        for (i, &ai) in a.iter().enumerate() {
            if ai.is_zero() {
                continue;
            }
            let tbl = &self.mul_tables[i];
            for (j, &bj) in b.iter().enumerate() {
                if bj.is_zero() {
                    continue;
                }
                let scale = ai.mul(bj);
                let col = &tbl[j * d..(j + 1) * d];
                for (dst, &c) in out.iter_mut().zip(col.iter()) {
                    if !c.is_zero() {
                        *dst = dst.add(scale.mul(c));
                    }
                }
            }
        }
        out
    }

    /// Raise `a` to `exp` by binary powering.
    pub(crate) fn pow_vec(&self, a: &[Elem<F>], mut exp: u128) -> Vec<Elem<F>> {
        let mut acc = self.one.clone();
        if exp == 0 {
            return acc;
        }
        let mut base = a.to_vec();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = self.mul_vec(&acc, &base);
            }
            exp >>= 1;
            if exp > 0 {
                base = self.mul_vec(&base, &base);
            }
        }
        acc
    }

    /// Matrix of the `k`-linear `Q`-Frobenius endomorphism `z -> z^Q`
    /// (`Q = F::ORDER`), where column `j` is `e_j^Q`.
    pub(crate) fn frobenius_matrix(&self) -> Result<Matrix<F>, Error> {
        let d = self.dim;
        let mut mat = Matrix::<F>::zeros(d, d)?;
        let q = <F as Field>::ORDER;
        let mut ej = vec![Elem::<F>::ZERO; d];
        for j in 0..d {
            ej[j] = Elem::<F>::ONE;
            let img = self.pow_vec(&ej, q);
            for (r, &c) in img.iter().enumerate() {
                if !c.is_zero() {
                    mat.set(r, j, c);
                }
            }
            ej[j] = Elem::<F>::ZERO;
        }
        Ok(mat)
    }

    /// Exact nilradical `sqrt(0) = ker(z -> z^{Q^s})` where `Q^s >= dim`.
    ///
    /// Exact in every characteristic, including wild characteristic `p <= dim`.
    pub(crate) fn nilradical(&self) -> Result<Vec<Vec<Elem<F>>>, Error> {
        if self.dim == 0 {
            return Ok(Vec::new());
        }
        let frob = self.frobenius_matrix()?;
        let q = <F as Field>::ORDER;
        let target = self.dim as u128;
        let mut s = 1_u32;
        let mut power = q;
        while power < target {
            s = s.saturating_add(1);
            power = power.saturating_mul(q);
        }
        let frob_s = mat_pow(&frob, s)?;
        right_kernel_vecs(frob_s)
    }

    /// Minimal polynomial of `elem` over `k` via Krylov powers `1, elem, ...`.
    pub(crate) fn minimal_polynomial(&self, elem: &[Elem<F>]) -> Result<Polynomial<F>, Error> {
        let d = self.dim;
        let mut powers: Vec<Vec<Elem<F>>> = Vec::new();
        powers.push(self.one.clone());
        let mut cur = self.one.clone();
        for deg in 1..=d {
            cur = self.mul_vec(&cur, elem);
            // Build matrix whose columns are powers[0..deg] and check if `cur` lies in their span.
            let mut mat = Matrix::<F>::zeros(d, deg)?;
            for (c, p) in powers.iter().enumerate() {
                for (r, &v) in p.iter().enumerate() {
                    if !v.is_zero() {
                        mat.set(r, c, v);
                    }
                }
            }
            if let Some(coeffs) = solve_linear(mat, &cur)? {
                let mut poly_coeffs = try_reserve_vec(deg + 1, "minimal polynomial")?;
                for c in coeffs {
                    poly_coeffs.push(c.neg());
                }
                poly_coeffs.push(Elem::<F>::ONE);
                return Ok(Polynomial::from_coefficients(&poly_coeffs)?);
            }
            powers.push(cur.clone());
        }
        unreachable!("minimal polynomial degree never exceeds algebra dimension")
    }

    /// Compute the quotient algebra `B / I` given a basis of an ideal `I` of `B`.
    ///
    /// Returns `(quotient_algebra, projection_matrix, lift_basis)` where:
    /// - `projection_matrix` has shape `d_quot x dim(B)` mapping `B -> B/I`,
    /// - `lift_basis` has `d_quot` vectors in `B` forming a section `B/I -> B`.
    pub(crate) fn quotient(
        &self,
        ideal_basis: &[Vec<Elem<F>>],
    ) -> Result<QuotientAlgebra<F>, Error> {
        let d = self.dim;
        let (rref_ideal, ideal_pivots) = rref_rows(ideal_basis, d)?;
        let mut is_pivot = vec![false; d];
        for &p in &ideal_pivots {
            is_pivot[p] = true;
        }
        let mut free_cols = Vec::new();
        for (c, &piv) in is_pivot.iter().enumerate() {
            if !piv {
                free_cols.push(c);
            }
        }
        let dq = free_cols.len();
        // Reduction of standard vector e_j modulo ideal_rref:
        // If j is a free column (index k), image is e_k.
        // If j is pivot column ideal_pivots[row], e_j = -sum_{c in free} rref_ideal[row][c] * e_c mod I.
        let mut proj = Matrix::<F>::zeros(dq, d)?;
        let mut col_to_free = vec![usize::MAX; d];
        for (k, &fc) in free_cols.iter().enumerate() {
            col_to_free[fc] = k;
            proj.set(k, fc, Elem::<F>::ONE);
        }
        for (row_idx, &piv_col) in ideal_pivots.iter().enumerate() {
            for (k, &fc) in free_cols.iter().enumerate() {
                let c = rref_ideal[row_idx][fc];
                if !c.is_zero() {
                    proj.set(k, piv_col, c.neg());
                }
            }
        }
        let project_vec = |v: &[Elem<F>]| -> Vec<Elem<F>> {
            let mut out = vec![Elem::<F>::ZERO; dq];
            for (j, &vj) in v.iter().enumerate() {
                if vj.is_zero() {
                    continue;
                }
                for (r, slot) in out.iter_mut().enumerate() {
                    let p = proj.get(r, j);
                    if !p.is_zero() {
                        *slot = slot.add(vj.mul(p));
                    }
                }
            }
            out
        };

        let mut lift_basis = try_reserve_vec(dq, "quotient lift basis")?;
        for &fc in &free_cols {
            let mut v = vec![Elem::<F>::ZERO; d];
            v[fc] = Elem::<F>::ONE;
            lift_basis.push(v);
        }

        let q_one = project_vec(&self.one);
        let mut products = try_reserve_vec(dq, "quotient products")?;
        for i in 0..dq {
            let mut row = try_reserve_vec(dq, "quotient product row")?;
            for j in 0..dq {
                let prod_in_b = self.mul_vec(&lift_basis[i], &lift_basis[j]);
                row.push(project_vec(&prod_in_b));
            }
            products.push(row);
        }
        let quot = Self::from_products(dq, q_one, &products)?;
        Ok((quot, proj, lift_basis))
    }

    /// Decompose `B / sqrt(0)` into simple finite field factors `L_1 x ... x L_s`
    /// via the Berlekamp subalgebra `ker(Frob_Q - I)`.
    pub(crate) fn split_into_fields(&self) -> Result<Vec<FieldFactor<F>>, Error> {
        let nil = self.nilradical()?;
        let (reduced, proj_red, _lifts) = self.quotient(&nil)?;
        if reduced.dim == 0 {
            return Ok(Vec::new());
        }

        // Start with the whole reduced algebra represented by its full identity
        // projection `I` of shape `d_red x d_red`.
        let id_mat = Matrix::<F>::identity(reduced.dim)?;
        let mut components: Vec<(Self, Matrix<F>)> = Vec::new();
        split_reduced_recursive(reduced, id_mat, &mut components)?;

        let mut factors = try_reserve_vec(components.len(), "field factors")?;
        for (field_alg, red_to_comp) in components {
            let f_deg = field_alg.dim();
            let (modulus, comp_to_poly) = present_as_quotient_field(&field_alg)?;
            let plan = crate::geometry::new_modulus_plan(
                &modulus,
                "residue field modulus is not positive degree",
            )?;
            // Compose B -> B_red -> L_r -> k[T]/(h).
            let b_to_comp = mat_mul(&red_to_comp, &proj_red)?;
            let reduction_map = mat_mul(&comp_to_poly, &b_to_comp)?;
            let maximal_ideal_basis = right_kernel_vecs(reduction_map.clone())?;
            let (rref_m, _) = rref_rows(&maximal_ideal_basis, self.dim)?;
            let mut rref_key = Vec::new();
            for row in &rref_m {
                for &c in row {
                    rref_key.push(c.to_index());
                }
            }
            factors.push(FieldFactor {
                degree: f_deg,
                modulus,
                plan,
                reduction_map,
                maximal_ideal_basis,
                rref_key,
            });
        }

        // Deterministic sort by (degree, modulus coeff indices, rref_key).
        factors.sort_by(|a, b| {
            a.degree
                .cmp(&b.degree)
                .then_with(|| poly_index_key(&a.modulus).cmp(&poly_index_key(&b.modulus)))
                .then_with(|| a.rref_key.cmp(&b.rref_key))
        });

        Ok(factors)
    }
}

/// Recursive Berlekamp splitting of a reduced commutative `k`-algebra into
/// field components.
fn split_reduced_recursive<F: FieldBuffer>(
    alg: FiniteAlgebra<F>,
    proj_from_root: Matrix<F>,
    out: &mut Vec<(FiniteAlgebra<F>, Matrix<F>)>,
) -> Result<(), Error> {
    let d = alg.dim();
    if d == 0 {
        return Ok(());
    }
    if d == 1 {
        out.push((alg, proj_from_root));
        return Ok(());
    }
    let mut berlekamp_mat = alg.frobenius_matrix()?;
    for i in 0..d {
        let diag = berlekamp_mat.get(i, i).sub(Elem::<F>::ONE);
        berlekamp_mat.set(i, i, diag);
    }
    let berlekamp_basis = right_kernel_vecs(berlekamp_mat)?;
    if berlekamp_basis.len() <= 1 {
        // Simple field of degree `d`.
        out.push((alg, proj_from_root));
        return Ok(());
    }

    // Pick the first Berlekamp vector not in k * one.
    let one = alg.one();
    let separator = berlekamp_basis
        .iter()
        .find(|v| !is_scalar_multiple(v, one))
        .expect("Berlekamp dimension >= 2 guarantees a non-scalar separator");

    let min_poly = alg.minimal_polynomial(separator)?;
    let roots = base_field_roots(&min_poly)
        .map_err(|_| Error::GeometryOverflow {
            resource: "Berlekamp root extraction",
        })?
        .into_finite()
        .unwrap_or_default();
    debug_assert!(roots.len() >= 2);

    // For each root lambda of min_poly, quotient by the principal ideal (separator - lambda * 1).
    for root in roots {
        let mut shifted = separator.clone();
        for (slot, &o) in shifted.iter_mut().zip(one.iter()) {
            *slot = slot.sub(root.mul(o));
        }
        // Ideal generated by `shifted` = span { shifted * e_j : 0 <= j < d }.
        let mut ideal_gens = try_reserve_vec(d, "Berlekamp split ideal")?;
        let mut ej = vec![Elem::<F>::ZERO; d];
        for j in 0..d {
            ej[j] = Elem::<F>::ONE;
            ideal_gens.push(alg.mul_vec(&shifted, &ej));
            ej[j] = Elem::<F>::ZERO;
        }
        let (child, child_proj, _) = alg.quotient(&ideal_gens)?;
        if child.dim() > 0 {
            let combined_proj = mat_mul(&child_proj, &proj_from_root)?;
            split_reduced_recursive(child, combined_proj, out)?;
        }
    }
    Ok(())
}

/// Present a simple field algebra `L` of degree `f = dim(L)` as `k[T]/(h(T))`
/// by finding a deterministic primitive generator `theta`.
fn present_as_quotient_field<F: FieldBuffer>(
    field_alg: &FiniteAlgebra<F>,
) -> Result<(Polynomial<F>, Matrix<F>), Error> {
    let f = field_alg.dim();
    if f == 1 {
        // L = k: modulus T (so every element maps to its constant coeff c * 1).
        let modulus = Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
        let one_0 = field_alg.one()[0];
        let mut map = Matrix::<F>::zeros(1, 1)?;
        map.set(0, 0, one_0.inv());
        return Ok((modulus, map));
    }

    // Deterministic search for an element of minimal polynomial degree f:
    // 1. Try basis elements e_0, ..., e_{f-1}.
    // 2. Try pairwise combinations e_i + c * e_j for small c in presentation index order.
    // 3. Deterministic LCG fallback over L.
    let mut candidate = vec![Elem::<F>::ZERO; f];
    for i in 0..f {
        candidate.fill(Elem::<F>::ZERO);
        candidate[i] = Elem::<F>::ONE;
        let mp = field_alg.minimal_polynomial(&candidate)?;
        if mp.degree() == Some(f) {
            return build_generator_isomorphism(field_alg, &candidate, mp);
        }
    }
    let max_c = <F as Field>::ORDER.min(64);
    for i in 0..f {
        for j in (i + 1)..f {
            for idx in 1..max_c {
                let c = Elem::<F>::from_index(idx).expect("index below field order");
                candidate.fill(Elem::<F>::ZERO);
                candidate[i] = Elem::<F>::ONE;
                candidate[j] = c;
                let mp = field_alg.minimal_polynomial(&candidate)?;
                if mp.degree() == Some(f) {
                    return build_generator_isomorphism(field_alg, &candidate, mp);
                }
            }
        }
    }
    let mut state: u128 = 1;
    let q = <F as Field>::ORDER;
    loop {
        for slot in &mut candidate {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *slot = Elem::<F>::from_index(state % q).expect("index below field order");
        }
        let mp = field_alg.minimal_polynomial(&candidate)?;
        if mp.degree() == Some(f) {
            return build_generator_isomorphism(field_alg, &candidate, mp);
        }
    }
}

fn build_generator_isomorphism<F: FieldBuffer>(
    field_alg: &FiniteAlgebra<F>,
    theta: &[Elem<F>],
    modulus: Polynomial<F>,
) -> Result<(Polynomial<F>, Matrix<F>), Error> {
    let f = field_alg.dim();
    let mut basis_mat = Matrix::<F>::zeros(f, f)?;
    let mut cur = field_alg.one().to_vec();
    for col in 0..f {
        for (row, &v) in cur.iter().enumerate() {
            if !v.is_zero() {
                basis_mat.set(row, col, v);
            }
        }
        if col + 1 < f {
            cur = field_alg.mul_vec(&cur, theta);
        }
    }
    let inv = invert_square(basis_mat)?
        .expect("powers 1, theta, ..., theta^{f-1} form a basis of the degree-f field");
    Ok((modulus, inv))
}

fn is_scalar_multiple<F: FieldBuffer>(v: &[Elem<F>], one: &[Elem<F>]) -> bool {
    let Some((pivot_idx, &pivot_one)) = one.iter().enumerate().find(|(_, x)| !x.is_zero()) else {
        return true;
    };
    let scale = v[pivot_idx].mul(pivot_one.inv());
    v.iter()
        .zip(one.iter())
        .all(|(&vi, &oi)| vi == scale.mul(oi))
}

/// Canonical presentation-index key of a univariate polynomial's coefficients
/// (low degree first).
pub(crate) fn poly_index_key<F: FieldBuffer>(p: &Polynomial<F>) -> Vec<u128> {
    let Some(deg) = p.degree() else {
        return Vec::new();
    };
    (0..=deg).map(|i| p.coefficient(i).to_index()).collect()
}

#[cfg(test)]
mod tests {
    use fgf::{FiniteField, binary};

    use super::*;

    type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;

    #[test]
    fn algebra_zero_dim_and_edge_paths() {
        let m00 = Matrix::<Gf4>::zeros(2, 0).expect("2x0");
        assert_eq!(right_kernel_vecs(m00).expect("ok").len(), 0);
        assert_eq!(rref_rows::<Gf4>(&[], 2).expect("ok").0.len(), 0);
        assert_eq!(
            rref_rows(&[vec![Elem::<Gf4>::ZERO, Elem::<Gf4>::ZERO]], 2)
                .expect("ok")
                .0
                .len(),
            0
        );
        let mut scratch = SolveScratch::<Gf4>::new();
        let ple_0c = Ple::decompose(Matrix::<Gf4>::zeros(0, 2).expect("0x2"));
        assert_eq!(
            solve_with_ple(&ple_0c, &[], &mut scratch)
                .expect("ok")
                .expect("some")
                .len(),
            2
        );
        let ple_20 = Ple::decompose(Matrix::<Gf4>::zeros(2, 0).expect("2x0"));
        assert_eq!(
            solve_with_ple(&ple_20, &[Elem::ZERO, Elem::ZERO], &mut scratch)
                .expect("ok")
                .expect("some")
                .len(),
            0
        );
        assert_eq!(
            solve_with_ple(&ple_20, &[Elem::ONE, Elem::ZERO], &mut scratch).expect("ok"),
            None
        );
        assert_eq!(
            solve_linear(Matrix::<Gf4>::zeros(0, 2).expect("0x2"), &[])
                .expect("ok")
                .expect("some")
                .len(),
            2
        );
        assert_eq!(
            solve_linear(
                Matrix::<Gf4>::zeros(2, 0).expect("2x0"),
                &[Elem::ZERO, Elem::ZERO]
            )
            .expect("ok")
            .expect("some")
            .len(),
            0
        );
        assert_eq!(
            solve_linear(
                Matrix::<Gf4>::zeros(2, 0).expect("2x0"),
                &[Elem::ONE, Elem::ZERO]
            )
            .expect("ok"),
            None
        );
        assert!(
            invert_square(Matrix::<Gf4>::zeros(0, 0).expect("0x0"))
                .expect("ok")
                .is_some()
        );
        assert!(
            invert_square(Matrix::<Gf4>::zeros(2, 2).expect("2x2"))
                .expect("ok")
                .is_none()
        );
        let z02 = Matrix::<Gf4>::zeros(0, 2).expect("0x2");
        let z20 = Matrix::<Gf4>::zeros(2, 0).expect("2x0");
        assert_eq!(mat_mul(&z02, &z20).expect("ok").rows(), 0);
        let id2 = Matrix::<Gf4>::identity(2).expect("id2");
        assert_eq!(mat_pow(&id2, 0).expect("ok").get(0, 0), Elem::<Gf4>::ONE);
        assert!(is_scalar_multiple::<Gf4>(&[Elem::ZERO], &[Elem::ZERO]));
        assert_eq!(poly_index_key::<Gf4>(&Polynomial::zero()).len(), 0);
        let alg0 = FiniteAlgebra::<Gf4> {
            dim: 0,
            one: Vec::new(),
            mul_tables: Vec::new(),
        };
        assert_eq!(alg0.pow_vec(&[], 0).len(), 0);
        assert_eq!(alg0.nilradical().expect("ok").len(), 0);
        assert_eq!(alg0.split_into_fields().expect("ok").len(), 0);
    }
}
