//! Maximal orders, Pohst–Zassenhaus Round-2 normalization, Dedekind ideal
//! arithmetic, prime decomposition, valuations, codifferents, and exact
//! constants/genus certification for simple extensions `Fq(x)[y] / (f(x, y))`.

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::Matrix;
use order_domain::quotient::GroebnerBasis;
use poly_ring::poly::{
    BivariatePolynomial, ModulusPlan, MonomialOrder, MultiIndex, Polynomial, SparsePolynomial, Term,
};
use polymat::PolynomialMatrix;

use crate::algebra::{FieldFactor, FiniteAlgebra, right_kernel_vecs, rref_rows};
use crate::error::Error;
use crate::function::rational::poly_prime_valuation;
use crate::geometry::{
    checked_add, checked_mul, divide_exact_checked, elem_from_usize, factor_checked,
    new_modulus_plan, plan_inv_checked, to_i64_checked, to_usize_checked, try_reserve_vec,
    u64_to_usize_checked,
};
use crate::params::Limits;
use crate::place::residue::apply_reduction_map;

/// Monic defining equation `Y^n + sum_{j=0}^{n-1} a_j(t) Y^j = 0` over `Fq[t]`.
#[derive(Clone, Debug)]
pub(crate) struct MonicEquation<F: FieldBuffer> {
    pub(crate) degree: usize,
    /// `coeffs[j] = a_j(t)` for `0 <= j < degree`.
    pub(crate) coeffs: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> MonicEquation<F> {
    /// Construct from a user bivariate polynomial `f(x, y) = sum_{j=0}^n c_j(x) y^j`.
    ///
    /// Returns `(monic_eq, leading_coeff c_n(x), is_originally_monic)`.
    pub(crate) fn from_bivariate(
        f: &BivariatePolynomial<F>,
        limits: Limits,
    ) -> Result<(Self, Polynomial<F>, bool), Error> {
        let Some(n) = f.y_degree() else {
            return Err(Error::InvalidPolynomial {
                reason: "defining polynomial cannot be zero",
            });
        };
        if n == 0 {
            return Err(Error::InvalidPolynomial {
                reason: "defining polynomial must have positive y-degree",
            });
        }
        limits.check_extension_degree(n)?;

        let mut max_x_deg = 0_usize;
        for row in f.y_coefficients() {
            if let Some(d) = row.degree() {
                max_x_deg = max_x_deg.max(d);
            }
        }
        limits.check_coefficient_degree(max_x_deg)?;

        let mut c_rows: Vec<Polynomial<F>> = try_reserve_vec(n + 1, "bivariate rows")?;
        for j in 0..=n {
            c_rows.push(f.y_coefficient(j).cloned().unwrap_or_else(Polynomial::zero));
        }

        // Check content in Fq[x]: reject nonconstant x-content.
        let mut content = Polynomial::zero();
        for c in &c_rows {
            if !c.is_zero() {
                content = if content.is_zero() {
                    c.clone()
                } else {
                    content.gcd(c)?
                };
            }
        }
        if content.degree().is_some_and(|d| d > 0) {
            return Err(Error::InvalidPolynomial {
                reason: "defining polynomial has nonconstant content in x",
            });
        }

        let cn = c_rows[n].clone();
        if cn.is_zero() {
            return Err(Error::InvalidPolynomial {
                reason: "leading y-coefficient cannot be zero",
            });
        }
        let is_originally_monic = cn.degree() == Some(0);

        // Normalize by scalar leading coefficient of c_n so c_n is monic in x.
        let lc_inv = cn
            .leading_coefficient()
            .expect("nonzero leading y-coefficient")
            .inv();
        for row in &mut c_rows {
            row.scale_assign(lc_inv);
        }
        let cn_monic = c_rows[n].clone();

        // Rescale Y = c_n(x) * y:
        // f_tilde(x, Y) = Y^n + sum_{j=0}^{n-1} c_j(x) * c_n(x)^{n-1-j} * Y^j.
        let mut cn_powers = try_reserve_vec(n, "leading coefficient powers")?;
        cn_powers.push(Polynomial::one()?);
        for k in 1..n {
            let next = cn_powers[k - 1].multiply(&cn_monic)?;
            cn_powers.push(next);
        }
        let mut coeffs = try_reserve_vec(n, "monic defining coefficients")?;
        for j in 0..n {
            let scaled = c_rows[j].multiply(&cn_powers[n - 1 - j])?;
            coeffs.push(scaled);
        }

        let eq = Self { degree: n, coeffs };
        Ok((eq, cn_monic, is_originally_monic))
    }

    /// Check separability: `d f_tilde / d Y != 0`.
    pub(crate) fn is_derivative_nonzero(&self) -> bool {
        let n = self.degree;
        if !elem_from_usize::<F>(n).is_zero() {
            return true;
        }
        for (j, cj) in self.coeffs.iter().enumerate().skip(1) {
            let factor = elem_from_usize::<F>(j);
            if !factor.is_zero() && !cj.is_zero() {
                return true;
            }
        }
        false
    }

    /// Multiply two elements in `Fq[t][Y] / (f_tilde)` given as length-`n`
    /// coordinate vectors in `1, Y, ..., Y^{n-1}`.
    pub(crate) fn mul_elements(
        &self,
        a: &[Polynomial<F>],
        b: &[Polynomial<F>],
    ) -> Result<Vec<Polynomial<F>>, Error> {
        let n = self.degree;
        debug_assert_eq!(a.len(), n);
        debug_assert_eq!(b.len(), n);
        let len = checked_add(n, n, "element product length")? - 1;
        let mut prod = try_reserve_vec(len, "element product")?;
        prod.resize_with(len, Polynomial::zero);

        for (i, ai) in a.iter().enumerate() {
            if ai.is_zero() {
                continue;
            }
            for (j, bj) in b.iter().enumerate() {
                if bj.is_zero() {
                    continue;
                }
                let term = ai.multiply(bj)?;
                prod[i + j].add_assign(&term)?;
            }
        }

        // Reduce Y^k for k = 2n-2 down to n using Y^n = -sum_{j<n} a_j Y^j.
        for k in (n..len).rev() {
            let coeff = core::mem::replace(&mut prod[k], Polynomial::zero());
            if coeff.is_zero() {
                continue;
            }
            let shift = k - n;
            for j in 0..n {
                if !self.coeffs[j].is_zero() {
                    let term = coeff.multiply(&self.coeffs[j])?;
                    prod[shift + j].sub_assign(&term)?;
                }
            }
        }
        prod.truncate(n);
        Ok(prod)
    }

    /// Characteristic-exact Newton power sums `s_k = Tr(Y^k)` for `0 <= k <= 2n - 2`.
    pub(crate) fn trace_power_sums(&self) -> Result<Vec<Polynomial<F>>, Error> {
        let n = self.degree;
        let count = checked_mul(2, n, "power sum count")? - 1;
        let mut s: Vec<Polynomial<F>> = try_reserve_vec(count, "trace power sums")?;
        // e_m = a_{n - m} for 1 <= m <= n.
        let e = |m: usize| -> &Polynomial<F> { &self.coeffs[n - m] };

        s.push(Polynomial::constant(elem_from_usize::<F>(n))?);
        for k in 1..count {
            let mut acc = Polynomial::zero();
            let upper = k.min(n);
            for m in 1..upper {
                if !e(m).is_zero() && !s[k - m].is_zero() {
                    let term = e(m).multiply(&s[k - m])?;
                    acc.add_assign(&term)?;
                }
            }
            if k <= n {
                let k_elem = elem_from_usize::<F>(k);
                if !k_elem.is_zero() && !e(k).is_zero() {
                    let scaled = e(k).scaled(k_elem);
                    acc.add_assign(&scaled)?;
                }
            } else if !e(n).is_zero() && !s[k - n].is_zero() {
                let term = e(n).multiply(&s[k - n])?;
                acc.add_assign(&term)?;
            }
            acc.negate_assign();
            s.push(acc);
        }
        Ok(s)
    }

    /// Trace discriminant `Delta(t) = det(Tr(Y^{i + j})) in Fq[t]`.
    pub(crate) fn discriminant(&self) -> Result<Polynomial<F>, Error> {
        let n = self.degree;
        let sums = self.trace_power_sums()?;
        let mut entries =
            try_reserve_vec(checked_mul(n, n, "discriminant matrix")?, "disc entries")?;
        for i in 0..n {
            for j in 0..n {
                entries.push(sums[i + j].clone());
            }
        }
        let gram = PolynomialMatrix::from_entries(n, n, entries)?;
        Ok(gram.determinant()?)
    }

    /// Build the monic infinite equation `f_inf(u, Z) = 0` where `u = 1/x` and
    /// `Z = u^{k_inf} * Y`.
    pub(crate) fn infinite_equation(&self) -> Result<(usize, Self), Error> {
        let n = self.degree;
        let mut k_inf = 0_usize;
        for (j, aj) in self.coeffs.iter().enumerate() {
            if let Some(d) = aj.degree() {
                let gap = n - j;
                let ceil = d.div_ceil(gap);
                k_inf = k_inf.max(ceil);
            }
        }
        let mut inf_coeffs = try_reserve_vec(n, "infinite monic coefficients")?;
        for (j, aj) in self.coeffs.iter().enumerate() {
            if aj.is_zero() {
                inf_coeffs.push(Polynomial::zero());
                continue;
            }
            let shift = checked_mul(n - j, k_inf, "infinite equation shift")?;
            let mut u_coeffs = vec![Elem::<F>::ZERO; shift + 1];
            let deg = aj.degree().unwrap_or(0);
            for m in 0..=deg {
                let c = aj.coefficient(m);
                if !c.is_zero() {
                    u_coeffs[shift - m] = c;
                }
            }
            inf_coeffs.push(Polynomial::from_coefficients(&u_coeffs)?);
        }
        Ok((
            k_inf,
            Self {
                degree: n,
                coeffs: inf_coeffs,
            },
        ))
    }
}

/// Prime ideal data for a single prime `P` lying above a monic irreducible
/// `prime(t)` (`t = x` for finite orders, `t = u = 1/x` for infinite orders).
#[derive(Clone, Debug)]
pub(crate) struct PrimeIdealData<F: FieldBuffer> {
    /// Base monic irreducible polynomial `p(t)` (`u` at infinity).
    pub(crate) base_prime: Polynomial<F>,
    /// Total degree `[kappa(P) : Fq] = deg(p) * f`.
    pub(crate) total_degree: usize,
    /// Relative residue degree `f(P | p)`.
    pub(crate) residue_degree: usize,
    /// Ramification index `e(P | p)`.
    pub(crate) ramification_index: usize,
    /// Exact different exponent `d(P | p) = -v_P(O^vee)`.
    pub(crate) different_exponent: usize,
    /// Monic irreducible modulus `h_P(T)` of degree `total_degree`.
    pub(crate) residue_modulus: Polynomial<F>,
    /// `total_degree x (n * deg(p))` reduction homomorphism `O / pO -> kappa(P)`.
    pub(crate) reduction_map: Matrix<F>,
    /// Basis vectors of `P / pO` in `O / pO` (canonical RREF).
    pub(crate) maximal_ideal_basis: Vec<Vec<Elem<F>>>,
    /// Canonical RREF key of `P / pO` for deterministic tie-breaking.
    pub(crate) rref_key: Vec<u128>,
    /// Lift `alpha_hat in O` of the Cohen valuation multiplier `beta_P = alpha_hat / p`
    /// satisfying `v_P(beta_P) = -1` and `v_Q(beta_P) >= 0` for all `Q != P`.
    /// Stored as length-`n` polynomial coordinates in the order's `omega`-basis.
    pub(crate) cohen_num: Vec<Polynomial<F>>,
    /// Residue of `s_P = beta_P^{e_P} * p in O` inside `kappa(P)^times`.
    pub(crate) unit_scale_residue: Polynomial<F>,
    /// Canonical local uniformizer `t_P in P \ P^2`, stored in the order's
    /// `omega`-basis (length-`n` polynomial vector in `Fq[t]`).
    pub(crate) uniformizer_omega: Vec<Polynomial<F>>,
}

/// A free rank-`n` `Fq[t]`-order `O` containing `Fq[t][Y]` inside
/// `Fq(t)[Y] / (f_tilde)`.
///
/// Basis elements are `omega_i = (1 / denom(t)) * sum_{j=0}^{n-1} basis[i, j](t) * Y^j`.
#[derive(Clone, Debug)]
pub(crate) struct Order<F: FieldBuffer> {
    pub(crate) eq: MonicEquation<F>,
    pub(crate) denom: Polynomial<F>,
    /// `n x n` canonical Popov matrix `W(t)`: `omega = (1/d) * W * Y`.
    pub(crate) basis: PolynomialMatrix<F>,
    /// `n x n` polynomial matrix `C(t) = d(t) * W(t)^{-1}`: `Y = C * omega`.
    pub(crate) inv_basis: PolynomialMatrix<F>,
    /// `1 = sum_i one_in_omega[i](t) * omega_i`.
    pub(crate) one_in_omega: Vec<Polynomial<F>>,
    /// Structure constants `omega_i * omega_j = sum_k mul_table[i][j][k] * omega_k`.
    pub(crate) mul_table: Vec<Vec<Vec<Polynomial<F>>>>,
    /// `Tr(omega_k) in Fq[t]`.
    pub(crate) trace_of_omega: Vec<Polynomial<F>>,
    /// Codifferent `O^vee = (1 / codiff_denom) * codiff_basis * omega`.
    pub(crate) codiff_denom: Option<Polynomial<F>>,
    pub(crate) codiff_basis: Option<PolynomialMatrix<F>>,
}

/// A fractional ideal `I = (1 / denom) * basis * omega` of an `Order<F>`.
#[derive(Clone, Debug)]
pub(crate) struct FractionalIdeal<F: FieldBuffer> {
    pub(crate) denom: Polynomial<F>,
    pub(crate) basis: PolynomialMatrix<F>,
}

impl<F: FieldBuffer> Order<F> {
    /// Starting equation order `Fq[t][Y]`.
    pub(crate) fn equation_order(eq: MonicEquation<F>) -> Result<Self, Error> {
        let n = eq.degree;
        let denom = Polynomial::one()?;
        let basis = PolynomialMatrix::identity(n)?;
        Self::from_scaled_basis(eq, denom, basis)
    }

    /// Construct an order from a denominator `denom` and an `m x n` generator
    /// matrix (`m >= n`, rank `n`) over `Fq[t]`, Popov-reducing to a canonical
    /// `n x n` basis and precomputing `C = d W^{-1}` and structure constants.
    pub(crate) fn from_scaled_basis(
        eq: MonicEquation<F>,
        denom: Polynomial<F>,
        raw_basis: PolynomialMatrix<F>,
    ) -> Result<Self, Error> {
        let n = eq.degree;
        let (denom, basis) = canonicalize_module_basis(n, denom, raw_basis)?;

        // Compute C = d * W^{-1} in Fq[t]^{n x n}.
        let inv_basis = if denom.is_one() && is_identity_poly_matrix(&basis) {
            PolynomialMatrix::identity(n)?
        } else {
            compute_scaled_inverse(&basis, &denom)?
        };

        // Extract 1 = Y^0 in omega-basis: Y^0 = (1/d) * row_0(C) * omega?
        // Wait: W * Y_vec = d * omega_vec => C * omega_vec = Y_vec? Let's verify:
        // omega_i = (1/d) sum_j W_{i,j} Y^j  (row vector omega = (1/d) W Y)
        // Multiply on left by C where C W = d I:
        // C omega = (1/d) C W Y = Y !!
        // Wait: therefore Y^0 = sum_k C_{0, k} omega_k with NO division by d!
        let mut one_in_omega = try_reserve_vec(n, "order unit coords")?;
        for k in 0..n {
            one_in_omega.push(
                inv_basis
                    .entry(0, k)
                    .cloned()
                    .unwrap_or_else(Polynomial::zero),
            );
        }

        // Precompute structure constants omega_i * omega_j in omega-basis:
        // omega_i = (1/d) W_i * Y, omega_j = (1/d) W_j * Y
        // => omega_i * omega_j = (1/d^2) P * Y = (1/d^2) (P * C) * omega!
        // Since O is a ring, every entry of P * C is exactly divisible by d^2!
        let d_sq = denom.multiply(&denom)?;
        let mut mul_table: Vec<Vec<Vec<Polynomial<F>>>> =
            try_reserve_vec(n, "order multiplication table")?;
        for i in 0..n {
            let mut row_i = try_reserve_vec(n, "order mul row")?;
            let wi = matrix_row_vec(&basis, i);
            for j in 0..n {
                if let Some(prev_row) = mul_table.get(j) {
                    row_i.push(prev_row[i].clone());
                    continue;
                }
                let wj = matrix_row_vec(&basis, j);
                let prod_y = eq.mul_elements(&wi, &wj)?;
                let prod_omega_scaled = row_times_matrix(&prod_y, &inv_basis)?;
                let mut exact = try_reserve_vec(n, "exact structure constants")?;
                for entry in prod_omega_scaled {
                    if d_sq.is_one() {
                        exact.push(entry);
                    } else {
                        let q = divide_exact_checked(
                            &entry,
                            &d_sq,
                            "order structure constant division",
                        )?;
                        exact.push(q);
                    }
                }
                row_i.push(exact);
            }
            mul_table.push(row_i);
        }

        // Traces: Tr(omega_k) = sum_r mul_table[k][r][r].
        let mut trace_of_omega = try_reserve_vec(n, "order basis traces")?;
        for row_k in &mul_table {
            let mut tr = Polynomial::zero();
            for (r, row_kr) in row_k.iter().enumerate() {
                tr.add_assign(&row_kr[r])?;
            }
            trace_of_omega.push(tr);
        }

        Ok(Self {
            eq,
            denom,
            basis,
            inv_basis,
            one_in_omega,
            mul_table,
            trace_of_omega,
            codiff_denom: None,
            codiff_basis: None,
        })
    }

    /// Extension degree `n`.
    #[inline]
    pub(crate) const fn degree(&self) -> usize {
        self.eq.degree
    }

    /// Multiply two elements given in `omega`-coordinates over `Fq[t]`.
    pub(crate) fn mul_omega(
        &self,
        a: &[Polynomial<F>],
        b: &[Polynomial<F>],
    ) -> Result<Vec<Polynomial<F>>, Error> {
        let n = self.degree();
        debug_assert_eq!(a.len(), n);
        debug_assert_eq!(b.len(), n);
        let mut out = try_reserve_vec(n, "omega product")?;
        out.resize_with(n, Polynomial::zero);
        for (i, ai) in a.iter().enumerate() {
            if ai.is_zero() {
                continue;
            }
            for (j, bj) in b.iter().enumerate() {
                if bj.is_zero() {
                    continue;
                }
                let coeff = ai.multiply(bj)?;
                for (k, slot) in out.iter_mut().enumerate() {
                    let c = &self.mul_table[i][j][k];
                    if !c.is_zero() {
                        let term = coeff.multiply(c)?;
                        slot.add_assign(&term)?;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Convert an element `y_num / y_den` given in `Y`-coordinates to
    /// `(w_num, w_den)` in `omega`-coordinates (`sum w_num[i] omega_i / w_den`).
    pub(crate) fn y_to_omega(
        &self,
        y_num: &[Polynomial<F>],
        y_den: &Polynomial<F>,
    ) -> Result<(Vec<Polynomial<F>>, Polynomial<F>), Error> {
        // Y = C * omega => (y_num / y_den) * Y = (y_num * C / y_den) * omega.
        let raw = row_times_matrix(y_num, &self.inv_basis)?;
        reduce_poly_vec_fraction(raw, y_den.clone())
    }

    /// Convert an element `w_num / w_den` in `omega`-coordinates to
    /// `(y_num, y_den)` in `Y`-coordinates.
    pub(crate) fn omega_to_y(
        &self,
        w_num: &[Polynomial<F>],
        w_den: &Polynomial<F>,
    ) -> Result<(Vec<Polynomial<F>>, Polynomial<F>), Error> {
        // omega = (1/d) W * Y => (w_num / w_den) * omega = (w_num * W) / (d * w_den) * Y.
        let raw = row_times_matrix(w_num, &self.basis)?;
        let den = w_den.multiply(&self.denom)?;
        reduce_poly_vec_fraction(raw, den)
    }

    /// Populate the trace-dual codifferent `O^vee = G^{-1} * omega`.
    pub(crate) fn ensure_codifferent(&mut self) -> Result<(), Error> {
        if self.codiff_denom.is_some() {
            return Ok(());
        }
        let n = self.degree();
        let mut entries = try_reserve_vec(checked_mul(n, n, "codifferent gram")?, "gram entries")?;
        for i in 0..n {
            for j in 0..n {
                let mut tr = Polynomial::zero();
                for k in 0..n {
                    let c = &self.mul_table[i][j][k];
                    let tk = &self.trace_of_omega[k];
                    if !c.is_zero() && !tk.is_zero() {
                        let term = c.multiply(tk)?;
                        tr.add_assign(&term)?;
                    }
                }
                entries.push(tr);
            }
        }
        let gram = PolynomialMatrix::from_entries(n, n, entries)?;
        let (denom, inv) = invert_poly_matrix_bareiss(&gram)?.ok_or(Error::Inseparable)?;
        self.codiff_denom = Some(denom);
        self.codiff_basis = Some(inv);
        Ok(())
    }

    /// Build the finite `Fq`-algebra `B = O / p O` of dimension `n * deg(p)`.
    pub(crate) fn quotient_algebra(
        &self,
        prime: &Polynomial<F>,
    ) -> Result<(FiniteAlgebra<F>, ModulusPlan<F>), Error> {
        let n = self.degree();
        let dp = prime.degree().ok_or(Error::InvalidPolynomial {
            reason: "prime modulus cannot be zero",
        })?;
        if dp == 0 {
            return Err(Error::InvalidPolynomial {
                reason: "prime modulus must have positive degree",
            });
        }
        let plan = new_modulus_plan(prime, "invalid prime modulus")?;
        let dim = checked_mul(n, dp, "quotient algebra dimension")?;

        // Unit element: one_in_omega mod p.
        let mut one = vec![Elem::<F>::ZERO; dim];
        for (i, poly) in self.one_in_omega.iter().enumerate() {
            let red = plan.reduce(poly)?;
            for t in 0..dp {
                one[i * dp + t] = red.coefficient(t);
            }
        }

        // Precompute shifted structure constants x^s * mu_{i,j,k} mod p for 0 <= s <= 2*dp - 2.
        let mut products = try_reserve_vec(dim, "quotient algebra products")?;
        for table_i1 in &self.mul_table {
            for t1 in 0..dp {
                let mut row = try_reserve_vec(dim, "quotient algebra row")?;
                for table_i1_i2 in table_i1 {
                    for t2 in 0..dp {
                        let shift = t1 + t2;
                        let mut vec_prod = vec![Elem::<F>::ZERO; dim];
                        for (k, c) in table_i1_i2.iter().enumerate() {
                            if c.is_zero() {
                                continue;
                            }
                            let shifted = c.shifted(shift)?;
                            let red = plan.reduce(&shifted)?;
                            for t in 0..dp {
                                vec_prod[k * dp + t] = red.coefficient(t);
                            }
                        }
                        row.push(vec_prod);
                    }
                }
                products.push(row);
            }
        }
        let alg = FiniteAlgebra::from_products(dim, one, &products)?;
        Ok((alg, plan))
    }

    /// Maximize this order locally at a single monic irreducible `prime(t)` via
    /// Pohst–Zassenhaus Round-2 using exact Frobenius-power nilradicals.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn maximize_at_prime(
        mut self,
        prime: &Polynomial<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let n = self.degree();
        let dp = prime.degree().ok_or(Error::InvalidPolynomial {
            reason: "prime cannot be zero",
        })?;
        let dim = checked_mul(n, dp, "Round-2 algebra dimension")?;
        limits.check_workspace_bytes(checked_mul(
            checked_mul(dim, dim, "Round-2 workspace")?,
            F::BYTES,
            "Round-2 workspace bytes",
        )?)?;

        loop {
            let (alg, plan) = self.quotient_algebra(prime)?;
            let nil_basis = alg.nilradical()?;
            let m = nil_basis.len();
            if m == 0 {
                // O / pO is reduced => O is already p-maximal.
                break;
            }
            let (_red_alg, proj_quot, _lifts) = alg.quotient(&nil_basis)?;
            let d_red = dim - m;

            // Lift basis vectors of I_p = sqrt(0) to elements of O of t-degree < dp.
            let mut lifted_nil = try_reserve_vec(m, "lifted nilradical")?;
            for v in &nil_basis {
                lifted_nil.push(lift_quotient_vec(v, n, dp)?);
            }

            // Build linear system Phi: I_p -> (B (+) B/I_p)^m characterizing
            // u in I_p such that u_hat * v_a in p * I_p_tilde for all a = 0..m-1.
            let block_rows = checked_add(dim, d_red, "Round-2 multiplier block")?;
            let total_rows = checked_mul(m, block_rows, "Round-2 multiplier system")?;
            limits.check_workspace_bytes(checked_mul(
                checked_mul(total_rows, m, "Round-2 matrix entries")?,
                F::BYTES,
                "Round-2 matrix bytes",
            )?)?;

            let mut phi_mat = Matrix::<F>::zeros(total_rows, m)?;
            let mut q_poly = Polynomial::zero();
            let mut r_poly = Polynomial::zero();

            for (col, u_hat) in lifted_nil.iter().enumerate() {
                for (a, v_hat) in lifted_nil.iter().enumerate() {
                    let prod = self.mul_omega(u_hat, v_hat)?;
                    let row_base = a * block_rows;
                    let mut quot_vec = vec![Elem::<F>::ZERO; dim];
                    for (k, poly) in prod.iter().enumerate() {
                        if poly.is_zero() {
                            continue;
                        }
                        poly.div_rem_into(prime, &mut q_poly, &mut r_poly)
                            .map_err(|_| Error::GeometryOverflow {
                                resource: "Round-2 polynomial division",
                            })?;
                        // Condition 1: remainder r_poly == 0 in B = O / pO.
                        for t in 0..dp {
                            let c = r_poly.coefficient(t);
                            if !c.is_zero() {
                                phi_mat.set(row_base + k * dp + t, col, c);
                            }
                        }
                        // Condition 2: q_poly mod p in I_p <=> proj_quot(q mod p) == 0.
                        let q_red = plan.reduce(&q_poly)?;
                        for t in 0..dp {
                            quot_vec[k * dp + t] = q_red.coefficient(t);
                        }
                    }
                    // Apply proj_quot (d_red x dim) to quot_vec.
                    for r in 0..d_red {
                        let mut acc = Elem::<F>::ZERO;
                        for (c_idx, &qv) in quot_vec.iter().enumerate() {
                            if !qv.is_zero() {
                                let p_rc = proj_quot.get(r, c_idx);
                                if !p_rc.is_zero() {
                                    acc = acc.add(p_rc.mul(qv));
                                }
                            }
                        }
                        if !acc.is_zero() {
                            phi_mat.set(row_base + dim + r, col, acc);
                        }
                    }
                }
            }

            let ker_coords = right_kernel_vecs(phi_mat)?;
            if ker_coords.is_empty() {
                // O' == O => p-maximal!
                break;
            }

            // Enlarge O -> O' = O + sum_s Fq[t] * (w_hat_s / p).
            let r_count = ker_coords.len();
            let new_denom = self.denom.multiply(prime)?;
            let mut entries = try_reserve_vec(
                checked_mul(n + r_count, n, "enlarged order entries")?,
                "enlarged",
            )?;

            // Existing n rows scaled by prime: p * W.
            for i in 0..n {
                for j in 0..n {
                    let entry = self
                        .basis
                        .entry(i, j)
                        .cloned()
                        .unwrap_or_else(Polynomial::zero);
                    entries.push(entry.multiply(prime)?);
                }
            }

            // New r_count generator rows: sum_i g_{s,i}(t) * W_i (already over p * d).
            for coords in &ker_coords {
                let mut vec_in_b = vec![Elem::<F>::ZERO; dim];
                for (a, &ca) in coords.iter().enumerate() {
                    if ca.is_zero() {
                        continue;
                    }
                    for (slot, &nv) in vec_in_b.iter_mut().zip(nil_basis[a].iter()) {
                        if !nv.is_zero() {
                            *slot = slot.add(ca.mul(nv));
                        }
                    }
                }
                let w_hat = lift_quotient_vec(&vec_in_b, n, dp)?;
                let row_in_y = row_times_matrix(&w_hat, &self.basis)?;
                for poly in row_in_y {
                    entries.push(poly);
                }
            }

            let stacked = PolynomialMatrix::from_entries(n + r_count, n, entries)?;
            self = Self::from_scaled_basis(self.eq, new_denom, stacked)?;
        }

        Ok(self)
    }

    /// Compute the global finite maximal order of `eq` over `Fq[x]`.
    ///
    /// When `is_originally_monic && !force_round2`, uses `order-domain`'s
    /// `GroebnerBasis::is_unit()` smoothness fast path to skip Round-2 on
    /// smooth affine monic models.
    pub(crate) fn maximize_finite(
        eq: MonicEquation<F>,
        discriminant: &Polynomial<F>,
        is_originally_monic: bool,
        force_round2: bool,
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut order = Self::equation_order(eq)?;
        if discriminant.degree().is_none_or(|d| d <= 1) {
            order.ensure_codifferent()?;
            return Ok(order);
        }

        if is_originally_monic && !force_round2 && monic_affine_smooth_fast_path(&order.eq, limits)?
        {
            order.ensure_codifferent()?;
            return Ok(order);
        }

        let factors = factor_checked(discriminant, "discriminant factorization")?;
        for irr in factors {
            if irr.multiplicity < 2 {
                continue;
            }
            if order.denom.is_one() && dedekind_is_p_maximal(&order.eq, &irr.factor)? {
                continue;
            }
            order = order.maximize_at_prime(&irr.factor, limits)?;
        }
        order.ensure_codifferent()?;
        Ok(order)
    }

    /// Compute the infinite maximal order `O_inf` at the single prime `u = 1/x`.
    pub(crate) fn maximize_infinite(
        eq_inf: MonicEquation<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let mut order = Self::equation_order(eq_inf)?;
        let u_poly = Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
        if !dedekind_is_p_maximal(&order.eq, &u_poly)? {
            order = order.maximize_at_prime(&u_poly, limits)?;
        }
        order.ensure_codifferent()?;
        Ok(order)
    }

    /// Decompose `p * O` into prime ideals above a monic irreducible `prime(t)`.
    pub(crate) fn split_prime(
        &self,
        prime: &Polynomial<F>,
    ) -> Result<Vec<PrimeIdealData<F>>, Error> {
        let n = self.degree();
        let dp = prime.degree().ok_or(Error::InvalidPolynomial {
            reason: "prime modulus cannot be zero",
        })?;
        let dim = checked_mul(n, dp, "prime split dimension")?;
        let (alg, plan) = self.quotient_algebra(prime)?;
        let factors = alg.split_into_fields()?;

        let mut primes = try_reserve_vec(factors.len(), "prime ideals")?;
        for factor in factors {
            let data = self.build_prime_ideal_data(prime, dp, dim, &alg, &plan, factor)?;
            primes.push(data);
        }
        debug_assert_eq!(
            primes
                .iter()
                .map(|p| p.ramification_index * p.residue_degree)
                .sum::<usize>(),
            n,
            "sum(e_P * f_P) must equal extension degree n"
        );
        Ok(primes)
    }

    fn build_prime_ideal_data(
        &self,
        prime: &Polynomial<F>,
        dp: usize,
        dim: usize,
        alg: &FiniteAlgebra<F>,
        plan: &ModulusPlan<F>,
        factor: FieldFactor<F>,
    ) -> Result<PrimeIdealData<F>, Error> {
        let n = self.degree();
        let total_degree = factor.degree;
        debug_assert_eq!(total_degree % dp, 0);
        let residue_degree = total_degree / dp;

        // Canonical RREF of maximal_ideal_basis in B.
        let (rref_max, _) = rref_rows(&factor.maximal_ideal_basis, dim)?;

        // Compute Ann_B(P / pO) = { a in B : a * u = 0 for all u in P / pO }.
        let m_count = rref_max.len();
        let ann_rows = checked_mul(m_count, dim, "annihilator rows")?;
        let mut ann_mat = Matrix::<F>::zeros(ann_rows, dim)?;
        let mut ej = vec![Elem::<F>::ZERO; dim];
        for col in 0..dim {
            ej[col] = Elem::<F>::ONE;
            for (u_idx, u_vec) in rref_max.iter().enumerate() {
                let prod = alg.mul_vec(&ej, u_vec);
                let row_base = u_idx * dim;
                for (r, &v) in prod.iter().enumerate() {
                    if !v.is_zero() {
                        ann_mat.set(row_base + r, col, v);
                    }
                }
            }
            ej[col] = Elem::<F>::ZERO;
        }
        let ann_basis = right_kernel_vecs(ann_mat)?;
        debug_assert!(
            !ann_basis.is_empty(),
            "Ann_B(P/pO) must have dimension deg(P) >= 1"
        );
        // Canonicalize annihilator basis and pick first nonzero vector as alpha_hat.
        let (ann_rref, _) = rref_rows(&ann_basis, dim)?;
        let cohen_num = lift_quotient_vec(&ann_rref[0], n, dp)?;

        // Determine e(P | p) by counting how many times beta_P = cohen_num / p
        // multiplies p * 1 while staying inside O.
        let mut cur: Vec<Polynomial<F>> = try_reserve_vec(n, "ramification probe")?;
        for c in &self.one_in_omega {
            cur.push(c.multiply(prime)?);
        }
        let mut e = 0_usize;
        let mut last_unit = cur.clone();
        loop {
            let next = self.mul_omega(&cohen_num, &cur)?;
            if let Some(divided) = divide_poly_vec_exact(&next, prime) {
                e += 1;
                cur = divided;
                last_unit.clone_from(&cur);
            } else {
                break;
            }
        }
        debug_assert!(e >= 1 && e <= n);

        // Compute residue of s_P = beta_P^{e_P} * p = last_unit in kappa(P)^times.
        let unit_vec = self.omega_to_quotient_vec(&last_unit, dp, plan)?;
        let unit_scale_residue = apply_reduction_map(&factor.reduction_map, &unit_vec)?;
        debug_assert!(!unit_scale_residue.is_zero());

        // Construct provisional PrimeIdealData to evaluate valuations for
        // uniformizer and codifferent.
        let mut p_in_omega = try_reserve_vec(n, "prime in omega")?;
        for c in &self.one_in_omega {
            p_in_omega.push(c.multiply(prime)?);
        }
        let mut data = PrimeIdealData {
            base_prime: prime.clone(),
            total_degree,
            residue_degree,
            ramification_index: e,
            different_exponent: 0,
            residue_modulus: factor.modulus,
            reduction_map: factor.reduction_map,
            maximal_ideal_basis: rref_max.clone(),
            rref_key: factor.rref_key,
            cohen_num,
            unit_scale_residue,
            uniformizer_omega: p_in_omega,
        };

        // If e > 1, find first canonical RREF generator of P/pO with v_P == 1.
        if e > 1 {
            let mut found = false;
            for u_vec in &rref_max {
                let u_hat = lift_quotient_vec(u_vec, n, dp)?;
                let one_poly = Polynomial::one()?;
                if self.valuation_omega(&data, &u_hat, &one_poly)? == Some(1) {
                    data.uniformizer_omega = u_hat;
                    found = true;
                    break;
                }
            }
            debug_assert!(found, "P \\ P^2 must contain a basis element of P / pO");
        }

        // Exact different exponent d(P | p) = -min_i v_P(omega_i^vee).
        if let (Some(cd_den), Some(cd_mat)) = (&self.codiff_denom, &self.codiff_basis) {
            let mut min_v = i64::MAX;
            for i in 0..n {
                let row = matrix_row_vec(cd_mat, i);
                if let Some(v) = self.valuation_omega(&data, &row, cd_den)? {
                    min_v = min_v.min(v);
                }
            }
            debug_assert!(min_v <= 0);
            data.different_exponent = to_usize_checked(-min_v, "different exponent")?;
        }

        Ok(data)
    }

    /// Project an `omega`-coordinate polynomial vector into `B = O / pO`.
    pub(crate) fn omega_to_quotient_vec(
        &self,
        w: &[Polynomial<F>],
        dp: usize,
        plan: &ModulusPlan<F>,
    ) -> Result<Vec<Elem<F>>, Error> {
        let n = self.degree();
        let dim = checked_mul(n, dp, "quotient projection dim")?;
        let mut out = vec![Elem::<F>::ZERO; dim];
        for (i, poly) in w.iter().enumerate() {
            if poly.is_zero() {
                continue;
            }
            let red = plan.reduce(poly)?;
            for t in 0..dp {
                out[i * dp + t] = red.coefficient(t);
            }
        }
        Ok(out)
    }

    /// Exact valuation `v_P(w_num / w_den)` in `omega`-coordinates (`Ok(None)`
    /// for zero).
    #[allow(clippy::too_many_lines)]
    pub(crate) fn valuation_omega(
        &self,
        prime_data: &PrimeIdealData<F>,
        w_num: &[Polynomial<F>],
        w_den: &Polynomial<F>,
    ) -> Result<Option<i64>, Error> {
        if w_num.iter().all(Polynomial::is_zero) {
            return Ok(None);
        }
        let p = &prime_data.base_prime;
        let is_var = is_variable_poly(p);
        let e = to_i64_checked(prime_data.ramification_index, "ramification index")?;

        // Strip common p-powers from w_num and w_den.
        let vd = if is_var {
            poly_var_valuation(w_den)
        } else {
            poly_prime_valuation(w_den, p)?
        };
        let mut min_vn = i64::MAX;
        for entry in w_num {
            if !entry.is_zero() {
                let v = if is_var {
                    poly_var_valuation(entry)
                } else {
                    poly_prime_valuation(entry, p)?
                };
                min_vn = min_vn.min(v);
                if min_vn == 0 {
                    break;
                }
            }
        }
        let base_v = (min_vn - vd)
            .checked_mul(e)
            .ok_or(Error::GeometryOverflow {
                resource: "valuation scaling",
            })?;

        let min_vn_u = usize::try_from(min_vn).unwrap_or(0);
        let z = if is_var {
            shift_poly_vec_down(w_num, min_vn_u)?
        } else {
            let p_pow = poly_pow(p, min_vn_u)?;
            let mut out = try_reserve_vec(self.degree(), "valuation numerator")?;
            for entry in w_num {
                if entry.is_zero() || min_vn_u == 0 {
                    out.push(entry.clone());
                } else {
                    out.push(divide_exact_checked(entry, &p_pow, "valuation strip")?);
                }
            }
            out
        };

        // Count how many times multiplying by beta_P = cohen_num / p stays in O,
        // using adaptive p^M precision to prevent degree blowup.
        let mut prec = 8_usize;
        loop {
            let max_steps = prec - 1;
            let mut v_extra = 0_i64;
            let mut completed = false;
            if is_var {
                let mut cur = z.clone();
                for entry in &mut cur {
                    entry.truncate(prec);
                }
                for _ in 0..max_steps {
                    let prod = self.mul_omega(&prime_data.cohen_num, &cur)?;
                    if let Some(mut div) = divide_poly_vec_exact_var(&prod) {
                        v_extra = v_extra.checked_add(1).ok_or(Error::GeometryOverflow {
                            resource: "valuation count",
                        })?;
                        for entry in &mut div {
                            entry.truncate(prec);
                        }
                        cur = div;
                    } else {
                        completed = true;
                        break;
                    }
                }
            } else {
                let p_mod = poly_pow(p, prec)?;
                let mod_plan = new_modulus_plan(&p_mod, "p-adic valuation modulus")?;
                let mut cur = try_reserve_vec(self.degree(), "p-adic cur")?;
                for poly in &z {
                    cur.push(mod_plan.reduce(poly)?);
                }
                for _ in 0..max_steps {
                    let prod = self.mul_omega(&prime_data.cohen_num, &cur)?;
                    if let Some(div) = divide_poly_vec_exact(&prod, p) {
                        v_extra = v_extra.checked_add(1).ok_or(Error::GeometryOverflow {
                            resource: "valuation count",
                        })?;
                        // Reduce mod p^{prec - steps} (even reducing mod p^prec keeps
                        // exactness up to step max_steps because every division drops
                        // precision by at most 1).
                        cur = div;
                        for entry in &mut cur {
                            *entry = mod_plan.reduce(entry)?;
                        }
                    } else {
                        completed = true;
                        break;
                    }
                }
            }
            if completed {
                let total = base_v.checked_add(v_extra).ok_or(Error::GeometryOverflow {
                    resource: "total valuation",
                })?;
                return Ok(Some(total));
            }
            prec = checked_mul(prec, 2, "p-adic valuation precision")?;
        }
    }

    /// Evaluate `z = w_num / w_den` at prime `P`, returning `Ok(None)` on a pole
    /// (`v_P(z) < 0`) and `Ok(Some(rep))` in `kappa(P) = Fq[T]/(h_P)` otherwise.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn evaluate_omega_at_prime(
        &self,
        prime_data: &PrimeIdealData<F>,
        w_num: &[Polynomial<F>],
        w_den: &Polynomial<F>,
    ) -> Result<Option<Polynomial<F>>, Error> {
        if w_num.iter().all(Polynomial::is_zero) {
            return Ok(Some(Polynomial::zero()));
        }
        let Some(v_total) = self.valuation_omega(prime_data, w_num, w_den)? else {
            return Ok(Some(Polynomial::zero()));
        };
        if v_total < 0 {
            return Ok(None);
        }
        if v_total > 0 {
            return Ok(Some(Polynomial::zero()));
        }

        // Now v_P(w_num / w_den) == 0.
        let p = &prime_data.base_prime;
        let dp = p.degree().expect("prime has positive degree");
        let p_plan = new_modulus_plan(p, "invalid base prime")?;
        let res_plan = new_modulus_plan(&prime_data.residue_modulus, "invalid residue modulus")?;

        let vd = poly_prime_valuation(w_den, p)?;
        let mut min_vn = i64::MAX;
        for entry in w_num {
            if !entry.is_zero() {
                min_vn = min_vn.min(poly_prime_valuation(entry, p)?);
                if min_vn == 0 {
                    break;
                }
            }
        }
        let strip = min_vn.min(vd);
        let strip_u = usize::try_from(strip).unwrap_or(0);
        let p_strip = poly_pow(p, strip_u)?;

        let mut u = try_reserve_vec(self.degree(), "eval num")?;
        for entry in w_num {
            if strip_u == 0 || entry.is_zero() {
                u.push(entry.clone());
            } else {
                u.push(divide_exact_checked(
                    entry,
                    &p_strip,
                    "eval numerator strip",
                )?);
            }
        }
        let d_reduced = if strip_u == 0 {
            w_den.clone()
        } else {
            divide_exact_checked(w_den, &p_strip, "eval denominator strip")?
        };
        let rem_vd = usize::try_from(vd - strip).unwrap_or(0);
        let p_rem = poly_pow(p, rem_vd)?;
        let d_coprime = if rem_vd == 0 {
            d_reduced
        } else {
            divide_exact_checked(&d_reduced, &p_rem, "eval coprime denominator")?
        };

        // Multiply u by beta_P^{rem_vd * e_P} to cancel p^{rem_vd} at P while
        // staying inside O; reduce mod p^{steps + 1} to keep degrees bounded.
        let steps = checked_mul(rem_vd, prime_data.ramification_index, "eval beta steps")?;
        if steps > 0 {
            let p_mod = poly_pow(p, steps + 1)?;
            let mod_plan = new_modulus_plan(&p_mod, "eval beta modulus")?;
            for entry in &mut u {
                *entry = mod_plan.reduce(entry)?;
            }
            for _ in 0..steps {
                let prod = self.mul_omega(&prime_data.cohen_num, &u)?;
                u = divide_poly_vec_exact(&prod, p).ok_or(Error::GeometryOverflow {
                    resource: "exact beta step in evaluation",
                })?;
                for entry in &mut u {
                    *entry = mod_plan.reduce(entry)?;
                }
            }
        }

        let u_vec = self.omega_to_quotient_vec(&u, dp, &p_plan)?;
        let u_res = apply_reduction_map(&prime_data.reduction_map, &u_vec)?;

        // Denominator residue: (s_P^{rem_vd} * d_coprime(P)) in kappa(P)^times.
        let mut d_in_omega = try_reserve_vec(self.degree(), "eval denom in omega")?;
        for c in &self.one_in_omega {
            d_in_omega.push(c.multiply(&d_coprime)?);
        }
        let d_vec = self.omega_to_quotient_vec(&d_in_omega, dp, &p_plan)?;
        let mut d_res = apply_reduction_map(&prime_data.reduction_map, &d_vec)?;
        if rem_vd > 0 {
            let scale_pow = res_plan.pow(&prime_data.unit_scale_residue, rem_vd as u128)?;
            d_res = res_plan.multiply(&d_res, &scale_pow)?;
        }
        let d_inv = plan_inv_checked(&res_plan, &d_res)?;
        let val = res_plan.multiply(&u_res, &d_inv)?;
        Ok(Some(val))
    }

    /// Construct the unit fractional ideal `O`.
    pub(crate) fn unit_ideal(&self) -> Result<FractionalIdeal<F>, Error> {
        Ok(FractionalIdeal {
            denom: Polynomial::one()?,
            basis: PolynomialMatrix::identity(self.degree())?,
        })
    }

    /// Construct the integral prime ideal `P` as a fractional ideal of `O`.
    pub(crate) fn prime_ideal(
        &self,
        prime_data: &PrimeIdealData<F>,
    ) -> Result<FractionalIdeal<F>, Error> {
        let n = self.degree();
        let dp = prime_data
            .base_prime
            .degree()
            .expect("prime has positive degree");
        let m = prime_data.maximal_ideal_basis.len();
        let rows = n + m;
        let mut entries = try_reserve_vec(checked_mul(rows, n, "prime ideal entries")?, "ideal")?;
        // Generators p * omega_i
        for i in 0..n {
            for j in 0..n {
                entries.push(if i == j {
                    prime_data.base_prime.clone()
                } else {
                    Polynomial::zero()
                });
            }
        }
        // Generators u_hat_a
        for u_vec in &prime_data.maximal_ideal_basis {
            let u_hat = lift_quotient_vec(u_vec, n, dp)?;
            for poly in u_hat {
                entries.push(poly);
            }
        }
        let mat = PolynomialMatrix::from_entries(rows, n, entries)?;
        let (denom, basis) = canonicalize_module_basis(n, Polynomial::one()?, mat)?;
        Ok(FractionalIdeal { denom, basis })
    }

    /// Construct the inverse prime ideal `P^{-1} = (1 / p) * (p * O + alpha_hat * O)`.
    pub(crate) fn inverse_prime_ideal(
        &self,
        prime_data: &PrimeIdealData<F>,
    ) -> Result<FractionalIdeal<F>, Error> {
        let n = self.degree();
        let rows = checked_mul(2, n, "inverse prime ideal rows")?;
        let mut entries = try_reserve_vec(
            checked_mul(rows, n, "inverse prime ideal entries")?,
            "inv ideal",
        )?;
        // p * omega_i
        for i in 0..n {
            for j in 0..n {
                entries.push(if i == j {
                    prime_data.base_prime.clone()
                } else {
                    Polynomial::zero()
                });
            }
        }
        // alpha_hat * omega_i
        let mut ei = vec![Polynomial::zero(); n];
        for i in 0..n {
            ei[i] = Polynomial::one()?;
            let prod = self.mul_omega(&prime_data.cohen_num, &ei)?;
            ei[i] = Polynomial::zero();
            for poly in prod {
                entries.push(poly);
            }
        }
        let mat = PolynomialMatrix::from_entries(rows, n, entries)?;
        let (denom, basis) = canonicalize_module_basis(n, prime_data.base_prime.clone(), mat)?;
        Ok(FractionalIdeal { denom, basis })
    }

    /// Multiply two fractional ideals `I * J` in `O`.
    pub(crate) fn mul_ideals(
        &self,
        lhs: &FractionalIdeal<F>,
        rhs: &FractionalIdeal<F>,
    ) -> Result<FractionalIdeal<F>, Error> {
        let n = self.degree();
        let denom = lhs.denom.multiply(&rhs.denom)?;
        let rows = checked_mul(n, n, "ideal product rows")?;
        let mut entries =
            try_reserve_vec(checked_mul(rows, n, "ideal product entries")?, "ideal prod")?;
        for i in 0..n {
            let ri = matrix_row_vec(&lhs.basis, i);
            for j in 0..n {
                let rj = matrix_row_vec(&rhs.basis, j);
                let prod = self.mul_omega(&ri, &rj)?;
                for poly in prod {
                    entries.push(poly);
                }
            }
        }
        let mat = PolynomialMatrix::from_entries(rows, n, entries)?;
        let (denom, basis) = canonicalize_module_basis(n, denom, mat)?;
        Ok(FractionalIdeal { denom, basis })
    }

    /// Raise a fractional ideal to a nonnegative integer exponent `exp`.
    pub(crate) fn pow_ideal(
        &self,
        base: &FractionalIdeal<F>,
        mut exp: u64,
    ) -> Result<FractionalIdeal<F>, Error> {
        let mut acc = self.unit_ideal()?;
        if exp == 0 {
            return Ok(acc);
        }
        let mut cur = base.clone();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = self.mul_ideals(&acc, &cur)?;
            }
            exp >>= 1;
            if exp > 0 {
                cur = self.mul_ideals(&cur, &cur)?;
            }
        }
        Ok(acc)
    }

    /// Scale a fractional ideal by `p(t)^k` (`k > 0` multiplies numerator,
    /// `k < 0` multiplies denominator).
    pub(crate) fn scale_ideal_by_poly_power(
        &self,
        ideal: &FractionalIdeal<F>,
        poly: &Polynomial<F>,
        exp: i64,
    ) -> Result<FractionalIdeal<F>, Error> {
        if exp == 0 {
            return Ok(ideal.clone());
        }
        let n = self.degree();
        let abs_e = u64_to_usize_checked(exp.unsigned_abs(), "ideal polynomial shift exponent")?;
        let factor = poly_pow(poly, abs_e)?;
        if exp > 0 {
            let mut entries = try_reserve_vec(checked_mul(n, n, "scaled ideal")?, "scaled ideal")?;
            for i in 0..n {
                for j in 0..n {
                    let e = ideal
                        .basis
                        .entry(i, j)
                        .cloned()
                        .unwrap_or_else(Polynomial::zero);
                    entries.push(e.multiply(&factor)?);
                }
            }
            let mat = PolynomialMatrix::from_entries(n, n, entries)?;
            let (denom, basis) = canonicalize_module_basis(n, ideal.denom.clone(), mat)?;
            Ok(FractionalIdeal { denom, basis })
        } else {
            let denom = ideal.denom.multiply(&factor)?;
            let (denom, basis) = canonicalize_module_basis(n, denom, ideal.basis.clone())?;
            Ok(FractionalIdeal { denom, basis })
        }
    }
}

/// Fast monic affine smoothness check via `order-domain`: if
/// `(f, df/dx, df/dy)` is the unit ideal in `Fq[x, y]`, the affine plane curve
/// is smooth and `Fq[x][y]` is already the finite maximal order.
fn monic_affine_smooth_fast_path<F: FieldBuffer>(
    eq: &MonicEquation<F>,
    limits: Limits,
) -> Result<bool, Error> {
    let n = eq.degree;
    // Skip for very high degree where multivariate Buchberger could exceed a
    // quick check; fall back cleanly to Dedekind + Round-2 if limits hit.
    if n > 12 {
        return Ok(false);
    }
    let f = monic_eq_to_sparse(eq);
    let fx = sparse_partial_x(&f);
    let fy = sparse_partial_y(&f);
    let od_limits = limits.to_order_domain().with_max_relations(256);
    match GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[f, fx, fy], od_limits) {
        Ok(gb) => Ok(gb.is_unit()),
        Err(order_domain::error::Error::ResourceLimit { .. }) => Ok(false),
        Err(e) => Err(Error::from(e)),
    }
}

fn monic_eq_to_sparse<F: FieldBuffer>(eq: &MonicEquation<F>) -> SparsePolynomial<F, 2> {
    let mut terms = Vec::new();
    // Y^n
    terms.push(Term {
        exponents: MultiIndex::new([0, eq.degree]),
        coefficient: Elem::<F>::ONE,
    });
    for (j, aj) in eq.coeffs.iter().enumerate() {
        if let Some(dx) = aj.degree() {
            for i in 0..=dx {
                let c = aj.coefficient(i);
                if !c.is_zero() {
                    terms.push(Term {
                        exponents: MultiIndex::new([i, j]),
                        coefficient: c,
                    });
                }
            }
        }
    }
    SparsePolynomial::from_terms(terms)
}

fn sparse_partial_x<F: FieldBuffer>(p: &SparsePolynomial<F, 2>) -> SparsePolynomial<F, 2> {
    let mut terms = Vec::new();
    for t in p.terms() {
        let ex = t.exponents.exponents()[0];
        if ex == 0 {
            continue;
        }
        let factor = elem_from_usize::<F>(ex);
        let c = t.coefficient.mul(factor);
        if !c.is_zero() {
            terms.push(Term {
                exponents: MultiIndex::new([ex - 1, t.exponents.exponents()[1]]),
                coefficient: c,
            });
        }
    }
    SparsePolynomial::from_terms(terms)
}

fn sparse_partial_y<F: FieldBuffer>(p: &SparsePolynomial<F, 2>) -> SparsePolynomial<F, 2> {
    let mut terms = Vec::new();
    for t in p.terms() {
        let ey = t.exponents.exponents()[1];
        if ey == 0 {
            continue;
        }
        let factor = elem_from_usize::<F>(ey);
        let c = t.coefficient.mul(factor);
        if !c.is_zero() {
            terms.push(Term {
                exponents: MultiIndex::new([t.exponents.exponents()[0], ey - 1]),
                coefficient: c,
            });
        }
    }
    SparsePolynomial::from_terms(terms)
}

/// Dedekind's criterion for an equation order `Fq[t][Y] / (f_tilde)` at a
/// monic irreducible `p(t)` of degree 1 (fast path; returns `false` for
/// higher-degree primes so Round-2 handles them directly).
fn dedekind_is_p_maximal<F: FieldBuffer>(
    eq: &MonicEquation<F>,
    prime: &Polynomial<F>,
) -> Result<bool, Error> {
    if prime.degree() != Some(1) {
        return Ok(false);
    }
    // prime = t - alpha  =>  alpha = -prime[0].
    let alpha = prime.coefficient(0).neg();
    let n = eq.degree;
    // f_bar(Y) = f_tilde(alpha, Y) in Fq[Y].
    let mut f_bar_coeffs = try_reserve_vec(n + 1, "Dedekind f_bar")?;
    for cj in &eq.coeffs {
        f_bar_coeffs.push(cj.evaluate(alpha));
    }
    f_bar_coeffs.push(Elem::<F>::ONE);
    let f_bar = Polynomial::from_coefficients(&f_bar_coeffs)?;

    let sqf = f_bar
        .square_free_factorization()
        .map_err(|_| Error::GeometryOverflow {
            resource: "Dedekind square-free factorization",
        })?;
    // g(Y) = radical of f_bar(Y); h(Y) = f_bar(Y) / g(Y).
    let mut g = Polynomial::one()?;
    let mut has_repeated = false;
    for entry in &sqf {
        g = g.multiply(&entry.factor)?;
        if entry.multiplicity >= 2 {
            has_repeated = true;
        }
    }
    if !has_repeated {
        // f_bar is square-free mod p => equation order is p-maximal.
        return Ok(true);
    }
    let h = divide_exact_checked(&f_bar, &g, "Dedekind quotient")?;
    // Lift g and h as constant-in-t polynomials; then g*h == f_bar(Y) has
    // constant-in-t coefficients, so m(Y) = ((f_tilde(t, Y) - f_bar(Y)) / (t - alpha)) mod (t - alpha)
    // is simply the coefficient of (t - alpha)^1 in f_tilde(t, Y), i.e., df_tilde/dt(alpha, Y)!
    let mut m_coeffs = try_reserve_vec(n, "Dedekind remainder")?;
    for cj in &eq.coeffs {
        let deriv = cj.formal_derivative()?;
        m_coeffs.push(deriv.evaluate(alpha));
    }
    let m_bar = Polynomial::from_coefficients(&m_coeffs)?;
    let gh = g.gcd(&h)?;
    let ghm = gh.gcd(&m_bar)?;
    Ok(ghm.degree().is_none_or(|d| d == 0))
}

/// Exact Bareiss fraction-free Gauss–Jordan inversion over `Fq[t]`.
///
/// Given a square `n x n` polynomial matrix `mat`, returns `Ok(None)` if
/// singular, or `Ok(Some((delta, adj)))` with monic `delta in Fq[t]`,
/// `gcd(delta, adj) = 1`, and `adj * mat = delta * I_n`.
type PolyMatrixInverse<F> = (Polynomial<F>, PolynomialMatrix<F>);

#[allow(clippy::too_many_lines)]
pub(crate) fn invert_poly_matrix_bareiss<F: FieldBuffer>(
    mat: &PolynomialMatrix<F>,
) -> Result<Option<PolyMatrixInverse<F>>, Error> {
    let (rows, cols) = mat.shape();
    debug_assert_eq!(rows, cols);
    let n = rows;
    if n == 0 {
        return Ok(Some((Polynomial::one()?, PolynomialMatrix::identity(0)?)));
    }

    let two_n = checked_mul(2, n, "Bareiss augmented width")?;
    let mut a: Vec<Vec<Polynomial<F>>> = try_reserve_vec(n, "Bareiss rows")?;
    for i in 0..n {
        let mut row = try_reserve_vec(two_n, "Bareiss row")?;
        for j in 0..n {
            row.push(mat.entry(i, j).cloned().unwrap_or_else(Polynomial::zero));
        }
        for j in 0..n {
            row.push(if i == j {
                Polynomial::one()?
            } else {
                Polynomial::zero()
            });
        }
        a.push(row);
    }

    let mut prev_piv = Polynomial::one()?;
    for k in 0..n {
        // Choose pivot row r >= k with minimal positive degree among nonzero entries.
        let mut best: Option<(usize, usize)> = None;
        for (r, row) in a.iter().enumerate().skip(k) {
            if let Some(d) = row[k].degree()
                && best.is_none_or(|(_, bd)| d < bd)
            {
                best = Some((r, d));
            }
        }
        let Some((piv_row, _)) = best else {
            return Ok(None);
        };
        if piv_row != k {
            a.swap(k, piv_row);
        }
        let piv = a[k][k].clone();
        let row_k = a[k].clone();

        for (i, row_i) in a.iter_mut().enumerate() {
            if i == k {
                continue;
            }
            let aik = row_i[k].clone();
            for (c, slot) in row_i.iter_mut().enumerate() {
                if c == k {
                    *slot = Polynomial::zero();
                    continue;
                }
                let lhs = piv.multiply(slot)?;
                let rhs = if aik.is_zero() || row_k[c].is_zero() {
                    Polynomial::zero()
                } else {
                    aik.multiply(&row_k[c])?
                };
                let diff = lhs.sub(&rhs)?;
                *slot = if prev_piv.is_one() || diff.is_zero() {
                    diff
                } else {
                    divide_exact_checked(&diff, &prev_piv, "Bareiss exact division")?
                };
            }
        }
        prev_piv = piv;
    }

    // Extract delta = prev_piv and Q = right half of a; cancel common gcd.
    let mut delta = prev_piv;
    let mut g = delta.clone();
    for row in &a {
        for entry in &row[n..] {
            if !entry.is_zero() {
                g = g.gcd(entry)?;
                if g.degree().is_none_or(|d| d == 0) {
                    break;
                }
            }
        }
        if g.degree().is_none_or(|d| d == 0) {
            break;
        }
    }

    let reduce_g = g.degree().is_some_and(|d| d > 0);
    if reduce_g {
        delta = divide_exact_checked(&delta, &g, "Bareiss delta gcd reduction")?;
    }
    let lc_inv = delta
        .leading_coefficient()
        .expect("nonzero determinant")
        .inv();
    delta.scale_assign(lc_inv);

    let mut q_entries = try_reserve_vec(checked_mul(n, n, "Bareiss inverse entries")?, "inv")?;
    for row in &a {
        for entry in &row[n..] {
            let mut val = if reduce_g && !entry.is_zero() {
                divide_exact_checked(entry, &g, "Bareiss entry gcd reduction")?
            } else {
                entry.clone()
            };
            val.scale_assign(lc_inv);
            q_entries.push(val);
        }
    }
    let q_mat = PolynomialMatrix::from_entries(n, n, q_entries)?;
    Ok(Some((delta, q_mat)))
}

/// Compute `C = d * W^{-1} in Fq[t]^{n x n}` using one `reduce_weak_popov_tracked`
/// call and `n` `membership_reduced_weak_popov` queries.
fn compute_scaled_inverse<F: FieldBuffer>(
    w: &PolynomialMatrix<F>,
    d: &Polynomial<F>,
) -> Result<PolynomialMatrix<F>, Error> {
    let (n, cols) = w.shape();
    debug_assert_eq!(n, cols);
    let zeros = vec![0_usize; n];
    let mut reduced = w.clone();
    let u = reduced.reduce_weak_popov_tracked(&zeros)?;
    let mut target = vec![Polynomial::zero(); n];
    let mut c_entries =
        try_reserve_vec(checked_mul(n, n, "scaled inverse entries")?, "scaled inv")?;
    for j in 0..n {
        target[j].clone_from(d);
        let witness = reduced
            .membership_reduced_weak_popov(&target, &zeros)?
            .ok_or(Error::GeometryOverflow {
                resource: "order inverse basis membership",
            })?;
        target[j] = Polynomial::zero();
        // row_j(C) = witness.quotients * U
        let row = row_times_matrix(&witness.quotients, &u)?;
        for entry in row {
            c_entries.push(entry);
        }
    }
    Ok(PolynomialMatrix::from_entries(n, n, c_entries)?)
}

/// Canonicalize an `m x n` (`m >= n`, rank `n`) module basis over `denom` via
/// untracked `reduce_popov(&zeros)`, dropping zero rows and cancelling common
/// `gcd(denom, basis)`.
pub(crate) fn canonicalize_module_basis<F: FieldBuffer>(
    n: usize,
    mut denom: Polynomial<F>,
    mut raw: PolynomialMatrix<F>,
) -> Result<(Polynomial<F>, PolynomialMatrix<F>), Error> {
    let zeros = vec![0_usize; n];
    raw.reduce_popov(&zeros)?;
    let (rows, cols) = raw.shape();
    debug_assert_eq!(cols, n);

    let mut kept_rows = try_reserve_vec(n, "canonical module rows")?;
    for r in 0..rows {
        let row = matrix_row_vec(&raw, r);
        if row.iter().any(|p| !p.is_zero()) {
            kept_rows.push(row);
        }
    }
    debug_assert_eq!(kept_rows.len(), n, "module basis must have exact rank n");

    // Cancel gcd of denom and all basis entries.
    let mut g = denom.clone();
    for row in &kept_rows {
        for p in row {
            if !p.is_zero() {
                g = g.gcd(p)?;
                if g.degree().is_none_or(|d| d == 0) {
                    break;
                }
            }
        }
        if g.degree().is_none_or(|d| d == 0) {
            break;
        }
    }
    let reduce_g = g.degree().is_some_and(|d| d > 0);
    if reduce_g {
        denom = divide_exact_checked(&denom, &g, "module denom gcd")?;
    }
    let lc_inv = denom.leading_coefficient().expect("nonzero denom").inv();
    denom.scale_assign(lc_inv);

    let mut entries = try_reserve_vec(checked_mul(n, n, "canonical basis entries")?, "basis")?;
    for row in kept_rows {
        for mut p in row {
            if reduce_g && !p.is_zero() {
                p = divide_exact_checked(&p, &g, "module entry gcd")?;
            }
            p.scale_assign(lc_inv);
            entries.push(p);
        }
    }
    let mut mat = PolynomialMatrix::from_entries(n, n, entries)?;
    // Re-normalize monic leading columns after possible scalar scaling.
    mat.reduce_popov(&zeros)?;
    Ok((denom, mat))
}

/// Extract row `r` of a `PolynomialMatrix` as a cloned `Vec<Polynomial<F>>`.
pub(crate) fn matrix_row_vec<F: FieldBuffer>(
    mat: &PolynomialMatrix<F>,
    r: usize,
) -> Vec<Polynomial<F>> {
    let (_, cols) = mat.shape();
    (0..cols)
        .map(|c| mat.entry(r, c).cloned().unwrap_or_else(Polynomial::zero))
        .collect()
}

/// Compute row-vector times polynomial matrix `v * M`.
pub(crate) fn row_times_matrix<F: FieldBuffer>(
    v: &[Polynomial<F>],
    m: &PolynomialMatrix<F>,
) -> Result<Vec<Polynomial<F>>, Error> {
    let (rows, cols) = m.shape();
    debug_assert_eq!(v.len(), rows);
    let mut out = try_reserve_vec(cols, "row times poly matrix")?;
    out.resize_with(cols, Polynomial::zero);
    for (r, vr) in v.iter().enumerate() {
        if vr.is_zero() {
            continue;
        }
        for (c, slot) in out.iter_mut().enumerate() {
            if let Some(entry) = m.entry(r, c)
                && !entry.is_zero()
            {
                let prod = vr.multiply(entry)?;
                slot.add_assign(&prod)?;
            }
        }
    }
    Ok(out)
}

/// Lift a vector of length `n * dp` from `O / pO` to `n` polynomials of
/// degree `< dp` in `Fq[t]`.
pub(crate) fn lift_quotient_vec<F: FieldBuffer>(
    v: &[Elem<F>],
    n: usize,
    dp: usize,
) -> Result<Vec<Polynomial<F>>, Error> {
    debug_assert_eq!(v.len(), n * dp);
    let mut out = try_reserve_vec(n, "lifted quotient vector")?;
    for i in 0..n {
        out.push(Polynomial::from_coefficients(&v[i * dp..(i + 1) * dp])?);
    }
    Ok(out)
}

/// Cached `p^prec` modulus plans and unit-scale residues for evaluating
/// `(v_P(z), (z * beta_P^{v_P(z)})(P))` in a single local Cohen-multiplier pass
/// without global uniformizer powering.
pub(crate) struct LocalPrimeCache<F: FieldBuffer> {
    is_var: bool,
    plans: Vec<(usize, ModulusPlan<F>)>,
    p_plan: ModulusPlan<F>,
    res_plan: ModulusPlan<F>,
    common_vd: i64,
    d_coprime_inv: Polynomial<F>,
    unit_scale: Polynomial<F>,
    unit_scale_inv: Polynomial<F>,
}

type ValLead<F> = Option<(i64, Vec<Elem<F>>)>;

impl<F: FieldBuffer> LocalPrimeCache<F> {
    pub(crate) fn new(
        order: &Order<F>,
        prime_data: &PrimeIdealData<F>,
        common_den: &Polynomial<F>,
    ) -> Result<Self, Error> {
        let p = &prime_data.base_prime;
        let is_var = is_variable_poly(p);
        let dp = p.degree().expect("prime has positive degree");
        let p_plan = new_modulus_plan(p, "invalid base prime")?;
        let res_plan = new_modulus_plan(&prime_data.residue_modulus, "invalid residue modulus")?;
        let common_vd = if is_var {
            poly_var_valuation(common_den)
        } else {
            poly_prime_valuation(common_den, p)?
        };
        let vd_u = usize::try_from(common_vd).unwrap_or(0);
        let d_coprime = if vd_u == 0 {
            common_den.clone()
        } else if is_var {
            shift_poly_down(common_den, vd_u)
        } else {
            let p_pow = poly_pow(p, vd_u)?;
            divide_exact_checked(common_den, &p_pow, "anchor coprime denominator")?
        };
        let mut d_in_omega = try_reserve_vec(order.degree(), "anchor denom in omega")?;
        for c in &order.one_in_omega {
            d_in_omega.push(c.multiply(&d_coprime)?);
        }
        let d_vec = order.omega_to_quotient_vec(&d_in_omega, dp, &p_plan)?;
        let d_res = apply_reduction_map(&prime_data.reduction_map, &d_vec)?;
        let d_coprime_inv = plan_inv_checked(&res_plan, &d_res)?;
        let unit_scale = res_plan.reduce(&prime_data.unit_scale_residue)?;
        let unit_scale_inv = plan_inv_checked(&res_plan, &unit_scale)?;
        Ok(Self {
            is_var,
            plans: Vec::new(),
            p_plan,
            res_plan,
            common_vd,
            d_coprime_inv,
            unit_scale,
            unit_scale_inv,
        })
    }

    /// Compute `(v_P(w_num / common_den), lead_vec)` in `kappa(P)` with respect
    /// to the local uniformizer `pi = beta_P^{-1}`, returning `Ok(None)` if
    /// `w_num == 0`.
    ///
    /// Because `s_P = (beta_P^e * p)(P)` is a unit in `kappa(P)^times`,
    /// scaling `cur_{v_extra}(P) / d_coprime(P)` by `s_P^{min_vn - common_vd}`
    /// yields `(z * beta_P^{v_P(z)})(P)` exactly for every valuation `v_P(z)`.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn valuation_and_lead(
        &mut self,
        order: &Order<F>,
        prime_data: &PrimeIdealData<F>,
        w_num: &[Polynomial<F>],
    ) -> Result<ValLead<F>, Error> {
        if w_num.iter().all(Polynomial::is_zero) {
            return Ok(None);
        }
        let p = &prime_data.base_prime;
        let dp = p.degree().expect("prime has positive degree");
        let e = to_i64_checked(prime_data.ramification_index, "ramification index")?;

        let mut min_vn = i64::MAX;
        for entry in w_num {
            if !entry.is_zero() {
                let v = if self.is_var {
                    poly_var_valuation(entry)
                } else {
                    poly_prime_valuation(entry, p)?
                };
                min_vn = min_vn.min(v);
                if min_vn == 0 {
                    break;
                }
            }
        }
        let base_v = (min_vn - self.common_vd)
            .checked_mul(e)
            .ok_or(Error::GeometryOverflow {
                resource: "valuation scaling",
            })?;

        let min_vn_u = usize::try_from(min_vn).unwrap_or(0);
        let z = if self.is_var {
            shift_poly_vec_down(w_num, min_vn_u)?
        } else {
            let p_pow = poly_pow(p, min_vn_u)?;
            let mut out = try_reserve_vec(order.degree(), "valuation numerator")?;
            for entry in w_num {
                if entry.is_zero() || min_vn_u == 0 {
                    out.push(entry.clone());
                } else {
                    out.push(divide_exact_checked(entry, &p_pow, "valuation strip")?);
                }
            }
            out
        };

        let mut prec = 8_usize;
        let (v_extra, unit_cur) = loop {
            let max_steps = prec - 1;
            let mut v_extra = 0_i64;
            let mut completed = false;
            let cur_out = if self.is_var {
                let mut cur = z.clone();
                for entry in &mut cur {
                    entry.truncate(prec);
                }
                for _ in 0..max_steps {
                    let prod = order.mul_omega(&prime_data.cohen_num, &cur)?;
                    if let Some(mut div) = divide_poly_vec_exact_var(&prod) {
                        v_extra = v_extra.checked_add(1).ok_or(Error::GeometryOverflow {
                            resource: "valuation count",
                        })?;
                        for entry in &mut div {
                            entry.truncate(prec);
                        }
                        cur = div;
                    } else {
                        completed = true;
                        break;
                    }
                }
                cur
            } else {
                let pos = if let Some(idx) = self.plans.iter().position(|(k, _)| *k == prec) {
                    idx
                } else {
                    let p_mod = poly_pow(p, prec)?;
                    let plan = new_modulus_plan(&p_mod, "p-adic valuation modulus")?;
                    self.plans.push((prec, plan));
                    self.plans.len() - 1
                };
                let mod_plan = &self.plans[pos].1;
                let mut cur = try_reserve_vec(order.degree(), "p-adic cur")?;
                for poly in &z {
                    cur.push(mod_plan.reduce(poly)?);
                }
                for _ in 0..max_steps {
                    let prod = order.mul_omega(&prime_data.cohen_num, &cur)?;
                    if let Some(div) = divide_poly_vec_exact(&prod, p) {
                        v_extra = v_extra.checked_add(1).ok_or(Error::GeometryOverflow {
                            resource: "valuation count",
                        })?;
                        cur = div;
                        for entry in &mut cur {
                            *entry = mod_plan.reduce(entry)?;
                        }
                    } else {
                        completed = true;
                        break;
                    }
                }
                cur
            };
            if completed {
                break (v_extra, cur_out);
            }
            prec = checked_mul(prec, 2, "p-adic valuation precision")?;
        };

        let total_v = base_v.checked_add(v_extra).ok_or(Error::GeometryOverflow {
            resource: "total valuation",
        })?;
        let cur_vec = order.omega_to_quotient_vec(&unit_cur, dp, &self.p_plan)?;
        let mut lead_res = apply_reduction_map(&prime_data.reduction_map, &cur_vec)?;
        lead_res = self.res_plan.multiply(&lead_res, &self.d_coprime_inv)?;
        let shift = min_vn - self.common_vd;
        if shift > 0 {
            let pow = self
                .res_plan
                .pow(&self.unit_scale, u128::from(shift.unsigned_abs()))?;
            lead_res = self.res_plan.multiply(&lead_res, &pow)?;
        } else if shift < 0 {
            let pow = self
                .res_plan
                .pow(&self.unit_scale_inv, u128::from(shift.unsigned_abs()))?;
            lead_res = self.res_plan.multiply(&lead_res, &pow)?;
        }
        debug_assert!(!lead_res.is_zero());
        let p_deg = prime_data.total_degree;
        let mut lead = vec![Elem::<F>::ZERO; p_deg];
        for (r, slot) in lead.iter_mut().enumerate() {
            *slot = lead_res.coefficient(r);
        }
        Ok(Some((total_v, lead)))
    }
}

#[inline]
fn is_variable_poly<F: FieldBuffer>(p: &Polynomial<F>) -> bool {
    p.degree() == Some(1) && p.coefficient(0).is_zero()
}

/// Exact `t`-adic valuation of a nonzero polynomial `a` (for prime `p(t) = t`).
#[inline]
fn poly_var_valuation<F: FieldBuffer>(a: &Polynomial<F>) -> i64 {
    let count = a.coefficient_count();
    for k in 0..count {
        if !a.coefficient(k).is_zero() {
            return i64::try_from(k).unwrap_or(0);
        }
    }
    0
}

fn shift_poly_down<F: FieldBuffer>(poly: &Polynomial<F>, shift: usize) -> Polynomial<F> {
    if shift == 0 || poly.is_zero() {
        return poly.clone();
    }
    let drop_bytes = shift * F::BYTES;
    let packed = poly.as_packed();
    if drop_bytes >= packed.len() {
        return Polynomial::zero();
    }
    Polynomial::from_packed(packed[drop_bytes..].to_vec())
        .expect("packed slice stays coefficient-aligned")
}

fn shift_poly_vec_down<F: FieldBuffer>(
    vec: &[Polynomial<F>],
    shift: usize,
) -> Result<Vec<Polynomial<F>>, Error> {
    let mut out = try_reserve_vec(vec.len(), "shift poly vec")?;
    for p in vec {
        out.push(shift_poly_down(p, shift));
    }
    Ok(out)
}

/// Divide every polynomial in `vec` by `t`, returning `None` if any constant
/// term is nonzero.
fn divide_poly_vec_exact_var<F: FieldBuffer>(vec: &[Polynomial<F>]) -> Option<Vec<Polynomial<F>>> {
    for entry in vec {
        if !entry.is_zero() && !entry.coefficient(0).is_zero() {
            return None;
        }
    }
    let mut out = Vec::with_capacity(vec.len());
    for entry in vec {
        out.push(shift_poly_down(entry, 1));
    }
    Some(out)
}

/// Divide every polynomial in `vec` by `divisor`, returning `None` if any
/// remainder is nonzero.
pub(crate) fn divide_poly_vec_exact<F: FieldBuffer>(
    vec: &[Polynomial<F>],
    divisor: &Polynomial<F>,
) -> Option<Vec<Polynomial<F>>> {
    let mut out = Vec::with_capacity(vec.len());
    let mut q = Polynomial::zero();
    let mut r = Polynomial::zero();
    for entry in vec {
        if entry.is_zero() {
            out.push(Polynomial::zero());
            continue;
        }
        entry.div_rem_into(divisor, &mut q, &mut r).ok()?;
        if !r.is_zero() {
            return None;
        }
        out.push(q.clone());
    }
    Some(out)
}

/// Reduce a polynomial vector fraction `(num, den)` by cancelling their common
/// GCD and normalizing `den` to be monic.
pub(crate) fn reduce_poly_vec_fraction<F: FieldBuffer>(
    mut num: Vec<Polynomial<F>>,
    mut den: Polynomial<F>,
) -> Result<(Vec<Polynomial<F>>, Polynomial<F>), Error> {
    if num.iter().all(Polynomial::is_zero) {
        return Ok((num, Polynomial::one()?));
    }
    let mut g = den.clone();
    for p in &num {
        if !p.is_zero() {
            g = g.gcd(p)?;
            if g.degree().is_none_or(|d| d == 0) {
                break;
            }
        }
    }
    if g.degree().is_some_and(|d| d > 0) {
        den = divide_exact_checked(&den, &g, "fraction denominator gcd")?;
        for p in &mut num {
            if !p.is_zero() {
                *p = divide_exact_checked(p, &g, "fraction numerator gcd")?;
            }
        }
    }
    if let Some(lc) = den.leading_coefficient()
        && !lc.is_one()
    {
        let inv = lc.inv();
        den.scale_assign(inv);
        for p in &mut num {
            p.scale_assign(inv);
        }
    }
    Ok((num, den))
}

/// Raise a univariate polynomial to a nonnegative `usize` exponent.
pub(crate) fn poly_pow<F: FieldBuffer>(
    base: &Polynomial<F>,
    mut exp: usize,
) -> Result<Polynomial<F>, Error> {
    let mut acc = Polynomial::one()?;
    if exp == 0 {
        return Ok(acc);
    }
    let mut cur = base.clone();
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc.multiply(&cur)?;
        }
        exp >>= 1;
        if exp > 0 {
            cur = cur.multiply(&cur)?;
        }
    }
    Ok(acc)
}

fn is_identity_poly_matrix<F: FieldBuffer>(m: &PolynomialMatrix<F>) -> bool {
    let (rows, cols) = m.shape();
    if rows != cols {
        return false;
    }
    for i in 0..rows {
        for j in 0..cols {
            let e = m.entry(i, j);
            if i == j {
                if !e.is_some_and(Polynomial::is_one) {
                    return false;
                }
            } else if !e.is_none_or(Polynomial::is_zero) {
                return false;
            }
        }
    }
    true
}
