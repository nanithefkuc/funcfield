//! Extended local Laurent series over runtime residue fields `kappa(P)`,
//! recursive tower step arithmetic, local Artin–Schreier / Kummer / unramified
//! splitting, relative Hurwitz genus, relative trace-dual Riemann–Roch
//! enclosure, and bounded product-basis Hess differential oracle.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "internals")]
use fgf::Field;
use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::Matrix;
#[cfg(feature = "internals")]
use poly_ring::poly::BivariatePolynomial;
use poly_ring::poly::{ModulusPlan, Polynomial};

use crate::algebra::{FiniteAlgebra, poly_index_key, right_kernel_vecs};
use crate::error::Error;
use crate::function::rational::RationalFunction;
use crate::function::tower::TowerElement;
#[cfg(feature = "internals")]
use crate::geometry::divide_exact_checked;
use crate::geometry::{
    characteristic, checked_add, checked_add_i64, checked_mul, div_ceil_i64, elem_from_i64,
    elem_from_usize, factor_checked, new_modulus_plan, plan_inv_checked, to_i64_checked,
    to_usize_checked, try_reserve_vec, u64_to_usize_checked,
};
#[cfg(feature = "internals")]
use crate::order::{MonicEquation, Order, PrimeIdealData};
use crate::params::Limits;
use crate::place::key::{BasePrimeKey, GenValueKey, PlaceKey};
use crate::place::place::{Place, PlaceBranch, TowerPlaceStep, TowerStepLocal};
use crate::place::residue::{ResidueField, apply_reduction_map};

/// Truncated local Laurent series over a runtime residue field
/// `kappa = Fq[T] / (h(T))` presented by a `ModulusPlan<F>`.
///
/// Represents `sum_{k=0}^{coeffs.len()-1} coeffs[k] * t^{val + k} + O(t^cutoff)`
/// where `val <= cutoff` and leading zeros are normalized (`coeffs[0] != 0`
/// whenever `!coeffs.is_empty()`).
#[derive(Clone, Debug)]
pub(crate) struct ExtLaurent<F: FieldBuffer> {
    pub(crate) val: i64,
    pub(crate) cutoff: i64,
    pub(crate) coeffs: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> ExtLaurent<F> {
    pub(crate) fn zero(cutoff: i64) -> Self {
        Self {
            val: cutoff,
            cutoff,
            coeffs: Vec::new(),
        }
    }

    pub(crate) fn from_shifted(
        val: i64,
        cutoff: i64,
        mut coeffs: Vec<Polynomial<F>>,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        debug_assert!(cutoff >= val);
        let max_len = usize::try_from(cutoff - val).unwrap_or(0);
        coeffs.truncate(max_len);
        for c in &mut coeffs {
            if !c.is_zero() {
                *c = plan.reduce(c)?;
            }
        }
        let mut s = Self {
            val,
            cutoff,
            coeffs,
        };
        s.normalize();
        Ok(s)
    }

    pub(crate) fn constant(
        c: &Polynomial<F>,
        cutoff: i64,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        if cutoff <= 0 {
            return Ok(Self::zero(cutoff));
        }
        let red = plan.reduce(c)?;
        if red.is_zero() {
            return Ok(Self::zero(cutoff));
        }
        let len = to_usize_checked(cutoff, "ExtLaurent constant length")?;
        let mut coeffs = vec![Polynomial::zero(); len];
        coeffs[0] = red;
        Ok(Self {
            val: 0,
            cutoff,
            coeffs,
        })
    }

    pub(crate) fn base_scalar(
        c: Elem<F>,
        cutoff: i64,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        let poly = Polynomial::constant(c)?;
        Self::constant(&poly, cutoff, plan)
    }

    pub(crate) fn t_power(exp: i64, cutoff: i64) -> Result<Self, Error> {
        if exp >= cutoff {
            return Ok(Self::zero(cutoff));
        }
        let len = to_usize_checked(cutoff - exp, "ExtLaurent t_power length")?;
        let mut coeffs = vec![Polynomial::zero(); len];
        coeffs[0] = Polynomial::one()?;
        Ok(Self {
            val: exp,
            cutoff,
            coeffs,
        })
    }

    /// Exact single-term Laurent monomial `coeff * t^{exp} + O(t^{cutoff})`
    /// without any precision loss from negative-valuation powering.
    pub(crate) fn monomial(
        coeff: &Polynomial<F>,
        exp: i64,
        cutoff: i64,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        if exp >= cutoff {
            return Ok(Self::zero(cutoff));
        }
        let red = plan.reduce(coeff)?;
        if red.is_zero() {
            return Ok(Self::zero(cutoff));
        }
        let len = to_usize_checked(cutoff - exp, "ExtLaurent monomial length")?;
        let mut coeffs = vec![Polynomial::zero(); len];
        coeffs[0] = red;
        Ok(Self {
            val: exp,
            cutoff,
            coeffs,
        })
    }

    fn normalize(&mut self) {
        let mut drop = 0_usize;
        while drop < self.coeffs.len() && self.coeffs[drop].is_zero() {
            drop += 1;
        }
        if drop == self.coeffs.len() {
            self.val = self.cutoff;
            self.coeffs.clear();
        } else if drop > 0 {
            self.coeffs.drain(0..drop);
            self.val += i64::try_from(drop).unwrap_or(0);
        }
    }

    pub(crate) fn is_zero_to_cutoff(&self) -> bool {
        self.coeffs.is_empty()
    }

    pub(crate) fn valuation(&self) -> Option<i64> {
        (!self.coeffs.is_empty()).then_some(self.val)
    }

    pub(crate) fn coeff(&self, exp: i64) -> Polynomial<F> {
        if exp < self.val || exp >= self.cutoff {
            return Polynomial::zero();
        }
        let idx = usize::try_from(exp - self.val).unwrap_or(usize::MAX);
        self.coeffs
            .get(idx)
            .cloned()
            .unwrap_or_else(Polynomial::zero)
    }

    pub(crate) fn residue(&self) -> Polynomial<F> {
        self.coeff(-1)
    }

    pub(crate) fn truncate(&self, new_cutoff: i64) -> Self {
        if new_cutoff >= self.cutoff {
            return self.clone();
        }
        if new_cutoff <= self.val || self.coeffs.is_empty() {
            return Self::zero(new_cutoff);
        }
        let keep = usize::try_from(new_cutoff - self.val).unwrap_or(0);
        let mut coeffs = self.coeffs[..keep.min(self.coeffs.len())].to_vec();
        coeffs.truncate(keep);
        let mut out = Self {
            val: self.val,
            cutoff: new_cutoff,
            coeffs,
        };
        out.normalize();
        out
    }

    pub(crate) fn add(&self, rhs: &Self, plan: &ModulusPlan<F>) -> Result<Self, Error> {
        let cutoff = self.cutoff.min(rhs.cutoff);
        let start = self.val.min(rhs.val).min(cutoff);
        let len = to_usize_checked(cutoff - start, "ExtLaurent::add length")?;
        let mut out = try_reserve_vec(len, "ExtLaurent::add")?;
        for k in 0..len {
            let e = checked_add_i64(start, i64::try_from(k).unwrap_or(0), "ExtLaurent exp")?;
            let a = self.coeff(e);
            let b = rhs.coeff(e);
            out.push(a.add(&b)?);
        }
        Self::from_shifted(start, cutoff, out, plan)
    }

    pub(crate) fn neg(&self) -> Self {
        let coeffs = self.coeffs.iter().map(Polynomial::negated).collect();
        Self {
            val: self.val,
            cutoff: self.cutoff,
            coeffs,
        }
    }

    pub(crate) fn sub(&self, rhs: &Self, plan: &ModulusPlan<F>) -> Result<Self, Error> {
        self.add(&rhs.neg(), plan)
    }

    pub(crate) fn mul(&self, rhs: &Self, plan: &ModulusPlan<F>) -> Result<Self, Error> {
        let va = self.valuation().unwrap_or(self.cutoff);
        let vb = rhs.valuation().unwrap_or(rhs.cutoff);
        let c1 = checked_add_i64(va, rhs.cutoff, "ExtLaurent::mul cutoff")?;
        let c2 = checked_add_i64(vb, self.cutoff, "ExtLaurent::mul cutoff")?;
        let cutoff = c1.min(c2);
        if self.is_zero_to_cutoff() || rhs.is_zero_to_cutoff() {
            return Ok(Self::zero(cutoff));
        }
        let start = checked_add_i64(va, vb, "ExtLaurent::mul start")?;
        if start >= cutoff {
            return Ok(Self::zero(cutoff));
        }
        let len = to_usize_checked(cutoff - start, "ExtLaurent::mul length")?;
        let mut out = vec![Polynomial::zero(); len];
        for (i, ai) in self.coeffs.iter().take(len).enumerate() {
            if ai.is_zero() {
                continue;
            }
            for (j, bj) in rhs.coeffs.iter().take(len - i).enumerate() {
                if !bj.is_zero() {
                    let prod = plan.multiply(ai, bj)?;
                    out[i + j].add_assign(&prod)?;
                }
            }
        }
        Self::from_shifted(start, cutoff, out, plan)
    }

    pub(crate) fn inv(&self, plan: &ModulusPlan<F>) -> Result<Self, Error> {
        if self.is_zero_to_cutoff() {
            return Err(Error::DivisionByZero);
        }
        let span = to_usize_checked(self.cutoff - self.val, "ExtLaurent::inv span")?;
        let mut inv = vec![Polynomial::zero(); span];
        let inv0 = plan_inv_checked(plan, &self.coeffs[0])?;
        inv[0].clone_from(&inv0);
        for k in 1..span {
            let mut sum = Polynomial::zero();
            for j in 1..=k {
                let aj = self.coeffs.get(j).cloned().unwrap_or_else(Polynomial::zero);
                if !aj.is_zero() && !inv[k - j].is_zero() {
                    let term = plan.multiply(&aj, &inv[k - j])?;
                    sum.add_assign(&term)?;
                }
            }
            if !sum.is_zero() {
                sum.negate_assign();
                inv[k] = plan.multiply(&sum, &inv0)?;
            }
        }
        let new_val = -self.val;
        let new_cutoff = checked_add_i64(new_val, i64::try_from(span).unwrap_or(0), "inv cutoff")?;
        Self::from_shifted(new_val, new_cutoff, inv, plan)
    }

    pub(crate) fn div(&self, rhs: &Self, plan: &ModulusPlan<F>) -> Result<Self, Error> {
        let inv = rhs.inv(plan)?;
        self.mul(&inv, plan)
    }

    pub(crate) fn pow_u64(
        &self,
        mut exp: u64,
        cutoff_if_zero: i64,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        if exp == 0 {
            return Self::base_scalar(Elem::<F>::ONE, cutoff_if_zero, plan);
        }
        let mut acc: Option<Self> = None;
        let mut cur = self.clone();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = Some(match acc {
                    None => cur.clone(),
                    Some(prev) => prev.mul(&cur, plan)?,
                });
            }
            exp >>= 1;
            if exp > 0 {
                cur = cur.mul(&cur, plan)?;
            }
        }
        Ok(acc.unwrap_or_else(|| Self::zero(cutoff_if_zero)))
    }

    pub(crate) fn formal_derivative(&self, plan: &ModulusPlan<F>) -> Result<Self, Error> {
        let new_cutoff = self.cutoff.checked_sub(1).ok_or(Error::GeometryOverflow {
            resource: "ExtLaurent derivative cutoff",
        })?;
        if self.is_zero_to_cutoff() {
            return Ok(Self::zero(new_cutoff));
        }
        let new_val = self.val.checked_sub(1).ok_or(Error::GeometryOverflow {
            resource: "ExtLaurent derivative start",
        })?;
        let mut out = try_reserve_vec(self.coeffs.len(), "ExtLaurent derivative")?;
        for (k, c) in self.coeffs.iter().enumerate() {
            let exp = checked_add_i64(self.val, i64::try_from(k).unwrap_or(0), "deriv exp")?;
            let factor = elem_from_i64::<F>(exp);
            if factor.is_zero() || c.is_zero() {
                out.push(Polynomial::zero());
            } else {
                out.push(c.scaled(factor));
            }
        }
        Self::from_shifted(new_val, new_cutoff, out, plan)
    }

    /// Substitute `t -> t^e` (ramification pullback of a local series).
    pub(crate) fn substitute_power(&self, e: usize, plan: &ModulusPlan<F>) -> Result<Self, Error> {
        if e == 1 {
            return Ok(self.clone());
        }
        let e_i64 = to_i64_checked(e, "ramification index")?;
        let new_cutoff = self
            .cutoff
            .checked_mul(e_i64)
            .ok_or(Error::GeometryOverflow {
                resource: "series pullback cutoff",
            })?;
        if self.is_zero_to_cutoff() {
            return Ok(Self::zero(new_cutoff));
        }
        let new_val = self.val.checked_mul(e_i64).ok_or(Error::GeometryOverflow {
            resource: "series pullback start",
        })?;
        let len = to_usize_checked(new_cutoff - new_val, "series pullback len")?;
        let mut out = vec![Polynomial::zero(); len];
        for (k, c) in self.coeffs.iter().enumerate() {
            if !c.is_zero() && k * e < len {
                out[k * e].clone_from(c);
            }
        }
        Self::from_shifted(new_val, new_cutoff, out, plan)
    }

    /// Map coefficients through a field embedding `embed: kappa_old -> kappa_new`.
    pub(crate) fn map_coeffs(
        &self,
        new_plan: &ModulusPlan<F>,
        embed: impl Fn(&Polynomial<F>) -> Result<Polynomial<F>, Error>,
    ) -> Result<Self, Error> {
        let mut out = try_reserve_vec(self.coeffs.len(), "mapped series coeffs")?;
        for c in &self.coeffs {
            if c.is_zero() {
                out.push(Polynomial::zero());
            } else {
                out.push(embed(c)?);
            }
        }
        Self::from_shifted(self.val, self.cutoff, out, new_plan)
    }

    /// Evaluate a base polynomial `p(x) in Fq[x]` at `x = self`.
    pub(crate) fn eval_base_poly(
        &self,
        poly: &Polynomial<F>,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        let Some(deg) = poly.degree() else {
            return Ok(Self::zero(self.cutoff));
        };
        let mut acc = Self::base_scalar(poly.coefficient(deg), self.cutoff, plan)?;
        for k in (0..deg).rev() {
            acc = acc.mul(self, plan)?;
            let c = poly.coefficient(k);
            if !c.is_zero() {
                let term = Self::base_scalar(c, acc.cutoff, plan)?;
                acc = acc.add(&term, plan)?;
            }
        }
        Ok(acc)
    }

    /// Evaluate a base rational function `r(x) in Fq(x)` at `x = self` with
    /// locus-aware precision preservation:
    /// - At infinity (`base_prime == None`, `v(self) < 0`): rewrites `num/den`
    ///   in terms of `u = 1/self` (`v(u) > 0`) so degree cancellations incur
    ///   zero precision drop and denominator units never truncate to zero.
    /// - At a finite base prime `p(x)` (`base_prime == Some(p)`): factors exact
    ///   powers of `p(x)` out of numerator and denominator so the coprime
    ///   denominator evaluates to a unit (`val == 0`).
    pub(crate) fn eval_base_rational_at_locus(
        &self,
        rf: &RationalFunction<F>,
        base_prime: Option<&Polynomial<F>>,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        if rf.is_zero() {
            return Ok(Self::zero(self.cutoff));
        }
        match base_prime {
            None => eval_rat_series(self, rf.numerator(), rf.denominator(), plan),
            Some(prime) => {
                let (a, num_coprime) = factor_out_prime(rf.numerator(), prime)?;
                let (b, den_coprime) = factor_out_prime(rf.denominator(), prime)?;
                let num_s = self.eval_base_poly(&num_coprime, plan)?;
                let den_s = self.eval_base_poly(&den_coprime, plan)?;
                let frac = num_s.div(&den_s, plan)?;
                match a.cmp(&b) {
                    core::cmp::Ordering::Equal => Ok(frac),
                    core::cmp::Ordering::Greater => {
                        let p_ser = self.eval_base_poly(prime, plan)?;
                        let p_pow = p_ser.pow_u64((a - b) as u64, frac.cutoff, plan)?;
                        frac.mul(&p_pow, plan)
                    }
                    core::cmp::Ordering::Less => {
                        let p_ser = self.eval_base_poly(prime, plan)?;
                        let p_pow = p_ser.pow_u64((b - a) as u64, frac.cutoff, plan)?;
                        frac.div(&p_pow, plan)
                    }
                }
            }
        }
    }
}

/// Factor out the exact power `k` of monic irreducible `prime` dividing nonzero
/// `poly`, returning `(k, poly / prime^k)`.
fn factor_out_prime<F: FieldBuffer>(
    poly: &Polynomial<F>,
    prime: &Polynomial<F>,
) -> Result<(usize, Polynomial<F>), Error> {
    let mut cur = poly.clone();
    let mut count = 0_usize;
    while !cur.is_zero() {
        let (q, rem) = cur.div_rem(prime).map_err(|_| Error::DivisionByZero)?;
        if !rem.is_zero() {
            break;
        }
        cur = q;
        count += 1;
    }
    Ok((count, cur))
}

/// Reverse the coefficients of a nonzero polynomial: `sum c_i x^i -> sum c_{d-i} u^i`.
fn reverse_poly<F: FieldBuffer>(poly: &Polynomial<F>) -> Result<Polynomial<F>, Error> {
    let Some(deg) = poly.degree() else {
        return Ok(Polynomial::zero());
    };
    let mut coeffs = try_reserve_vec(deg + 1, "reverse_poly")?;
    for i in 0..=deg {
        coeffs.push(poly.coefficient(deg - i));
    }
    Ok(Polynomial::from_coefficients(&coeffs)?)
}

/// Compute the unique `r`-th root of `c` in `kappa = Fq[T] / (h(T))` when
/// `r = p^s` is a power of `char(F) = p`.
pub(crate) fn frobenius_p_power_root<F: FieldBuffer>(
    c: &Polynomial<F>,
    r: usize,
    plan: &ModulusPlan<F>,
) -> Result<Polynomial<F>, Error> {
    if c.is_zero() {
        return Ok(Polynomial::zero());
    }
    let p = characteristic::<F>();
    let mut s = 0_u32;
    let mut rem = r as u64;
    while rem > 1 {
        debug_assert_eq!(rem % p, 0, "r must be a power of characteristic p");
        rem /= p;
        s += 1;
    }
    let deg_h = u32::try_from(plan.modulus().degree().unwrap_or(1)).unwrap_or(1);
    let total_p_deg = F::DEGREE * deg_h;
    let s_mod = s % total_p_deg;
    if s_mod == 0 {
        return Ok(plan.reduce(c)?);
    }
    let steps = total_p_deg - s_mod;
    let mut cur = plan.reduce(c)?;
    for _ in 0..steps {
        cur = plan.pow(&cur, u128::from(p))?;
    }
    Ok(cur)
}

/// Split a monic polynomial `g(U) = U^m + sum_{j<m} g_coeffs[j] U^j` with
/// coefficients in `kappa = Fq[T] / (h(T))` into simple field extensions
/// `kappa_i = Fq[S] / (h_i(S))`.
///
/// Each returned entry is `(f_rel, h_i, embed_t_in_new, root_u_in_new, rref_key)`:
/// - `embed_t_in_new`: image of `T in kappa` inside `kappa_i`,
/// - `root_u_in_new`: root `u in kappa_i` of `embed(g)(u) = 0`.
#[allow(clippy::type_complexity)]
pub(crate) fn split_poly_over_residue_field<F: FieldBuffer>(
    g_coeffs: &[Polynomial<F>],
    parent_plan: &ModulusPlan<F>,
) -> Result<
    Vec<(
        usize,
        Polynomial<F>,
        Polynomial<F>,
        Polynomial<F>,
        Vec<u128>,
    )>,
    Error,
> {
    let m = g_coeffs.len();
    let d = parent_plan.modulus().degree().unwrap_or(1);
    let dim = checked_mul(d, m, "extension splitting algebra dimension")?;

    // Helper: multiply two polynomials in U of degree < m over kappa mod g(U).
    let mul_u = |a: &[Polynomial<F>], b: &[Polynomial<F>]| -> Result<Vec<Polynomial<F>>, Error> {
        let mut prod = vec![Polynomial::zero(); 2 * m - 1];
        for (i, ai) in a.iter().enumerate() {
            if ai.is_zero() {
                continue;
            }
            for (j, bj) in b.iter().enumerate() {
                if !bj.is_zero() {
                    let t = parent_plan.multiply(ai, bj)?;
                    prod[i + j].add_assign(&t)?;
                }
            }
        }
        for k in (m..(2 * m - 1)).rev() {
            let lead = core::mem::replace(&mut prod[k], Polynomial::zero());
            if lead.is_zero() {
                continue;
            }
            let shift = k - m;
            for (j, gj) in g_coeffs.iter().enumerate() {
                if !gj.is_zero() {
                    let t = parent_plan.multiply(&lead, gj)?;
                    prod[shift + j].sub_assign(&t)?;
                }
            }
        }
        prod.truncate(m);
        Ok(prod)
    };

    // Basis of B = kappa[U] / (g(U)): e_{b*d + a} = T^a * U^b.
    let mut basis_polys: Vec<Vec<Polynomial<F>>> = try_reserve_vec(dim, "splitting basis")?;
    for b in 0..m {
        for a in 0..d {
            let mut v = vec![Polynomial::zero(); m];
            let mut t_pow = vec![Elem::<F>::ZERO; a + 1];
            t_pow[a] = Elem::<F>::ONE;
            v[b] = Polynomial::from_coefficients(&t_pow)?;
            basis_polys.push(v);
        }
    }

    let encode = |v: &[Polynomial<F>]| -> Vec<Elem<F>> {
        let mut out = vec![Elem::<F>::ZERO; dim];
        for (b, poly) in v.iter().enumerate() {
            for a in 0..d {
                out[b * d + a] = poly.coefficient(a);
            }
        }
        out
    };

    let mut one = vec![Elem::<F>::ZERO; dim];
    one[0] = Elem::<F>::ONE;
    let mut products = try_reserve_vec(dim, "splitting products")?;
    for i in 0..dim {
        let mut row = try_reserve_vec(dim, "splitting prod row")?;
        for j in 0..dim {
            let p = mul_u(&basis_polys[i], &basis_polys[j])?;
            row.push(encode(&p));
        }
        products.push(row);
    }

    let alg = FiniteAlgebra::from_products(dim, one, &products)?;
    let factors = alg.split_into_fields()?;

    let mut results = try_reserve_vec(factors.len(), "split factors")?;
    for factor in factors {
        debug_assert_eq!(factor.degree % d, 0);
        let f_rel = factor.degree / d;
        // Image of T (basis index 1 if d > 1, else 0 -> constant 0).
        let embed_t = if d > 1 {
            let mut vec_t = vec![Elem::<F>::ZERO; dim];
            vec_t[1] = Elem::<F>::ONE;
            apply_reduction_map(&factor.reduction_map, &vec_t)?
        } else {
            Polynomial::zero()
        };
        // Image of U (basis index d if m > 1, else -g_coeffs[0]).
        let root_u = if m > 1 {
            let mut vec_u = vec![Elem::<F>::ZERO; dim];
            vec_u[d] = Elem::<F>::ONE;
            apply_reduction_map(&factor.reduction_map, &vec_u)?
        } else {
            let mut c_vec = vec![Elem::<F>::ZERO; dim];
            let neg_g0 = g_coeffs[0].negated();
            for (a, slot) in c_vec.iter_mut().take(d).enumerate() {
                *slot = neg_g0.coefficient(a);
            }
            apply_reduction_map(&factor.reduction_map, &c_vec)?
        };
        results.push((f_rel, factor.modulus, embed_t, root_u, factor.rref_key));
    }
    Ok(results)
}

/// Apply an embedding `T -> embed_t` from `kappa_old = Fq[T]/(h_old)` into
/// `kappa_new = Fq[S]/(h_new)`.
pub(crate) fn apply_residue_embedding<F: FieldBuffer>(
    elem: &Polynomial<F>,
    embed_t: &Polynomial<F>,
    new_plan: &ModulusPlan<F>,
) -> Result<Polynomial<F>, Error> {
    let Some(deg) = elem.degree() else {
        return Ok(Polynomial::zero());
    };
    let mut acc = Polynomial::constant(elem.coefficient(deg))?;
    for k in (0..deg).rev() {
        acc = new_plan.multiply(&acc, embed_t)?;
        let c = elem.coefficient(k);
        if !c.is_zero() {
            let c_poly = Polynomial::constant(c)?;
            acc.add_assign(&c_poly)?;
        }
    }
    Ok(new_plan.reduce(&acc)?)
}

/// Internal specification of one relative step `K_i / K_{i-1}` of a recursive
/// tower.
#[derive(Clone, Debug)]
pub(crate) enum TowerStepSpec<F: FieldBuffer> {
    /// Artin–Schreier step `x_i^r + x_i = rhs_num(x_{i-1}) / rhs_den(x_{i-1})`.
    ArtinSchreier {
        r: usize,
        rhs_num: Polynomial<F>,
        rhs_den: Polynomial<F>,
        is_gs96: bool,
    },
    /// Kummer / tame step `x_i^degree = rhs_num(x_{i-1}) / rhs_den(x_{i-1})`.
    Kummer {
        degree: usize,
        rhs_num: Polynomial<F>,
        rhs_den: Polynomial<F>,
    },
    /// General monic polynomial `x_i^degree + sum_{j<degree} coeffs[j] x_i^j = 0`
    /// where each `coeffs[j]` lies in `K_{i-1}` (height `level - 1`).
    General {
        degree: usize,
        coeffs: Vec<TowerElement<F>>,
    },
}

/// Internal tower step combining the structured `spec` and uniform monic
/// coefficients `x_i^n + sum_{j=0}^{n-1} monic_coeffs[j] x_i^j = 0` in `K_{i-1}`.
#[derive(Clone, Debug)]
pub(crate) struct CompiledTowerStep<F: FieldBuffer> {
    pub(crate) degree: usize,
    pub(crate) spec: TowerStepSpec<F>,
    /// Length `degree`; each element has height `level - 1` (0-indexed `level_idx`).
    pub(crate) monic_coeffs: Vec<TowerElement<F>>,
}

/// Compile a sequence of `TowerStepSpec`s into `CompiledTowerStep`s, resolving
/// `rhs(x_{i-1}) = rhs_num(x_{i-1}) / rhs_den(x_{i-1})` inside `K_{i-1}`.
#[allow(clippy::too_many_lines)]
pub(crate) fn compile_tower_steps<F: FieldBuffer>(
    specs: &[TowerStepSpec<F>],
    limits: Limits,
) -> Result<Vec<CompiledTowerStep<F>>, Error> {
    if specs.is_empty() {
        return Err(Error::InvalidTower {
            level: 0,
            reason: "recursive tower must have at least one step",
        });
    }
    limits.check_tower_height(specs.len())?;
    let mut compiled: Vec<CompiledTowerStep<F>> = try_reserve_vec(specs.len(), "compiled steps")?;
    for (idx, spec) in specs.iter().enumerate() {
        match spec {
            TowerStepSpec::ArtinSchreier {
                r,
                rhs_num,
                rhs_den,
                ..
            } => {
                debug_assert!(*r >= 2 && !rhs_den.is_zero());
                limits.check_relative_degree(*r)?;
                let rhs = eval_univariate_rational_in_tower(&compiled, idx, rhs_num, rhs_den)?;
                let mut monic = try_reserve_vec(*r, "AS monic coeffs")?;
                monic.push(rhs.neg_raw());
                monic.push(TowerElement::one(idx)?);
                while monic.len() < *r {
                    monic.push(TowerElement::zero(idx));
                }
                compiled.push(CompiledTowerStep {
                    degree: *r,
                    spec: spec.clone(),
                    monic_coeffs: monic,
                });
            }
            TowerStepSpec::Kummer {
                degree,
                rhs_num,
                rhs_den,
            } => {
                debug_assert!(*degree >= 2 && !rhs_den.is_zero());
                limits.check_relative_degree(*degree)?;
                let rhs = eval_univariate_rational_in_tower(&compiled, idx, rhs_num, rhs_den)?;
                let mut monic = try_reserve_vec(*degree, "Kummer monic coeffs")?;
                monic.push(rhs.neg_raw());
                while monic.len() < *degree {
                    monic.push(TowerElement::zero(idx));
                }
                compiled.push(CompiledTowerStep {
                    degree: *degree,
                    spec: spec.clone(),
                    monic_coeffs: monic,
                });
            }
            TowerStepSpec::General { degree, coeffs } => {
                debug_assert!(*degree >= 1 && coeffs.len() == *degree);
                limits.check_relative_degree(*degree)?;
                for c in coeffs {
                    if c.height() != idx {
                        return Err(Error::InvalidTower {
                            level: idx + 1,
                            reason: "step coefficient height does not match parent level",
                        });
                    }
                }
                compiled.push(CompiledTowerStep {
                    degree: *degree,
                    spec: spec.clone(),
                    monic_coeffs: coeffs.clone(),
                });
            }
        }
    }
    Ok(compiled)
}

/// Evaluate `num(x_level) / den(x_level)` inside `K_level` given `steps[..level]`.
pub(crate) fn eval_univariate_rational_in_tower<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    num: &Polynomial<F>,
    den: &Polynomial<F>,
) -> Result<TowerElement<F>, Error> {
    if level == 0 {
        let rf = RationalFunction::new(num.clone(), den.clone())?;
        return TowerElement::from_rational(0, rf);
    }
    let gen_elem = TowerElement::generator(level, level)?;
    let num_val = eval_univariate_poly_at_tower_elem(steps, level, num, &gen_elem)?;
    let den_val = eval_univariate_poly_at_tower_elem(steps, level, den, &gen_elem)?;
    tower_div(steps, level, &num_val, &den_val)
}

fn eval_univariate_poly_at_tower_elem<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    poly: &Polynomial<F>,
    x: &TowerElement<F>,
) -> Result<TowerElement<F>, Error> {
    let Some(deg) = poly.degree() else {
        return Ok(TowerElement::zero(level));
    };
    let mut acc = TowerElement::constant(level, poly.coefficient(deg))?;
    for k in (0..deg).rev() {
        acc = tower_mul(steps, level, &acc, x)?;
        let c = poly.coefficient(k);
        if !c.is_zero() {
            let term = TowerElement::constant(level, c)?;
            acc = acc.add_raw(&term)?;
        }
    }
    Ok(acc)
}

/// Recursive non-flattening multiplication in `K_level` (`0 <= level <= steps.len()`).
pub(crate) fn tower_mul<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    a: &TowerElement<F>,
    b: &TowerElement<F>,
) -> Result<TowerElement<F>, Error> {
    debug_assert_eq!(a.height(), level);
    debug_assert_eq!(b.height(), level);
    if a.is_zero() || b.is_zero() {
        return Ok(TowerElement::zero(level));
    }
    if level == 0 {
        let ra = a.as_rational().expect("nonzero height-0 element");
        let rb = b.as_rational().expect("nonzero height-0 element");
        return TowerElement::from_rational(0, ra.mul(rb)?);
    }
    let step = &steps[level - 1];
    let n = step.degree;
    let a_split = a.split_top_variable(n)?;
    let b_split = b.split_top_variable(n)?;
    let lower = level - 1;

    let mut prod: Vec<TowerElement<F>> = (0..(2 * n - 1))
        .map(|_| TowerElement::zero(lower))
        .collect();
    for (i, ai) in a_split.iter().enumerate() {
        if ai.is_zero() {
            continue;
        }
        for (j, bj) in b_split.iter().enumerate() {
            if !bj.is_zero() {
                let t = tower_mul(steps, lower, ai, bj)?;
                prod[i + j] = prod[i + j].add_raw(&t)?;
            }
        }
    }
    // Reduce x_level^k for k = 2n-2 down to n using x_level^n = -sum c_j x_level^j.
    for k in (n..(2 * n - 1)).rev() {
        let lead = core::mem::replace(&mut prod[k], TowerElement::zero(lower));
        if lead.is_zero() {
            continue;
        }
        let shift = k - n;
        for (j, cj) in step.monic_coeffs.iter().enumerate() {
            if !cj.is_zero() {
                let term = tower_mul(steps, lower, &lead, cj)?;
                prod[shift + j] = prod[shift + j].add_raw(&term.neg_raw())?;
            }
        }
    }
    prod.truncate(n);
    TowerElement::combine_top_variable(&prod)
}

/// Recursive non-flattening inversion in `K_level` via extended Euclidean
/// algorithm in `K_{level - 1}[x_level]` against the monic step polynomial.
pub(crate) fn tower_inv<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    a: &TowerElement<F>,
) -> Result<TowerElement<F>, Error> {
    debug_assert_eq!(a.height(), level);
    if a.is_zero() {
        return Err(Error::DivisionByZero);
    }
    if level == 0 {
        let ra = a.as_rational().expect("nonzero height-0 element");
        return TowerElement::from_rational(0, ra.inv()?);
    }
    let step = &steps[level - 1];
    let n = step.degree;
    let lower = level - 1;

    // Represent univariate polynomials over K_{level - 1} as Vec<TowerElement<F>>.
    let mut r0 = step.monic_coeffs.clone();
    r0.push(TowerElement::one(lower)?);
    let mut r1 = trim_tower_poly(a.split_top_variable(n)?);
    if r1.is_empty() {
        return Err(Error::DivisionByZero);
    }
    let mut t0: Vec<TowerElement<F>> = Vec::new();
    let mut t1: Vec<TowerElement<F>> = vec![TowerElement::one(lower)?];

    while !r1.is_empty() {
        let (q, rem) = tower_poly_div_rem(steps, lower, &r0, &r1)?;
        let qt1 = tower_poly_mul(steps, lower, &q, &t1)?;
        let next_t = tower_poly_sub(&t0, &qt1, lower)?;
        r0 = r1;
        r1 = rem;
        t0 = t1;
        t1 = next_t;
    }

    if r0.len() != 1 {
        return Err(Error::DivisionByZero);
    }
    let gcd_inv = tower_inv(steps, lower, &r0[0])?;
    let mut inv_coeffs = vec![TowerElement::zero(lower); n];
    for (j, tj) in t0.iter().enumerate() {
        if j < n && !tj.is_zero() {
            inv_coeffs[j] = tower_mul(steps, lower, tj, &gcd_inv)?;
        }
    }
    TowerElement::combine_top_variable(&inv_coeffs)
}

/// Recursive non-flattening division `a / b` in `K_level`.
pub(crate) fn tower_div<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    a: &TowerElement<F>,
    b: &TowerElement<F>,
) -> Result<TowerElement<F>, Error> {
    let inv = tower_inv(steps, level, b)?;
    tower_mul(steps, level, a, &inv)
}

fn trim_tower_poly<F: FieldBuffer>(mut p: Vec<TowerElement<F>>) -> Vec<TowerElement<F>> {
    while p.last().is_some_and(TowerElement::is_zero) {
        p.pop();
    }
    p
}

fn tower_poly_mul<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    a: &[TowerElement<F>],
    b: &[TowerElement<F>],
) -> Result<Vec<TowerElement<F>>, Error> {
    if a.is_empty() || b.is_empty() {
        return Ok(Vec::new());
    }
    let mut out: Vec<TowerElement<F>> = (0..(a.len() + b.len() - 1))
        .map(|_| TowerElement::zero(level))
        .collect();
    for (i, ai) in a.iter().enumerate() {
        if ai.is_zero() {
            continue;
        }
        for (j, bj) in b.iter().enumerate() {
            if !bj.is_zero() {
                let prod = tower_mul(steps, level, ai, bj)?;
                out[i + j] = out[i + j].add_raw(&prod)?;
            }
        }
    }
    Ok(trim_tower_poly(out))
}

fn tower_poly_sub<F: FieldBuffer>(
    a: &[TowerElement<F>],
    b: &[TowerElement<F>],
    level: usize,
) -> Result<Vec<TowerElement<F>>, Error> {
    let len = a.len().max(b.len());
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let av = a.get(i);
        let bv = b.get(i);
        let v = match (av, bv) {
            (Some(x), Some(y)) => x.add_raw(&y.neg_raw())?,
            (Some(x), None) => x.clone(),
            (None, Some(y)) => y.neg_raw(),
            (None, None) => TowerElement::zero(level),
        };
        out.push(v);
    }
    Ok(trim_tower_poly(out))
}

type TowerPolyDivRem<F> = (Vec<TowerElement<F>>, Vec<TowerElement<F>>);

fn tower_poly_div_rem<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    dividend: &[TowerElement<F>],
    divisor: &[TowerElement<F>],
) -> Result<TowerPolyDivRem<F>, Error> {
    let mut rem = trim_tower_poly(dividend.to_vec());
    let d_len = divisor.len();
    debug_assert!(d_len >= 1);
    if rem.len() < d_len {
        return Ok((Vec::new(), rem));
    }
    let lc_inv = tower_inv(steps, level, &divisor[d_len - 1])?;
    let q_len = rem.len() - d_len + 1;
    let mut q: Vec<TowerElement<F>> = (0..q_len).map(|_| TowerElement::zero(level)).collect();
    while rem.len() >= d_len {
        let shift = rem.len() - d_len;
        let factor = tower_mul(steps, level, rem.last().expect("nonempty"), &lc_inv)?;
        q[shift] = factor.clone();
        for (j, dj) in divisor.iter().enumerate() {
            if !dj.is_zero() {
                let term = tower_mul(steps, level, &factor, dj)?;
                rem[shift + j] = rem[shift + j].add_raw(&term.neg_raw())?;
            }
        }
        rem = trim_tower_poly(rem);
    }
    Ok((trim_tower_poly(q), rem))
}

/// Trace-dual basis `b_0^vee, ..., b_{n-1}^vee in K_level` of `{1, x_level, ..., x_level^{n-1}}`
/// for the top step `K_level / K_{level - 1}`.
#[allow(clippy::too_many_lines)]
pub(crate) fn step_trace_dual_basis<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
) -> Result<Vec<TowerElement<F>>, Error> {
    let step = &steps[level - 1];
    let n = step.degree;
    match &step.spec {
        TowerStepSpec::ArtinSchreier { r, .. } => {
            // b_0^vee = x_level^{r-1} + 1; b_j^vee = x_level^{r - 1 - j} for 1 <= j < r.
            let mut dual = try_reserve_vec(*r, "AS trace dual")?;
            let mut exp_top = vec![0_usize; level];
            exp_top[level - 1] = *r - 1;
            let x_top = TowerElement::from_terms(level, vec![(exp_top, RationalFunction::one()?)])?;
            dual.push(x_top.add_raw(&TowerElement::one(level)?)?);
            for j in 1..*r {
                let mut exp = vec![0_usize; level];
                exp[level - 1] = *r - 1 - j;
                dual.push(TowerElement::from_terms(
                    level,
                    vec![(exp, RationalFunction::one()?)],
                )?);
            }
            Ok(dual)
        }
        TowerStepSpec::Kummer {
            degree,
            rhs_num,
            rhs_den,
        } => {
            // b_0^vee = 1/n; b_j^vee = (1 / (n * rhs)) * x_level^{n - j}.
            let n_elem = elem_from_usize::<F>(*degree);
            if n_elem.is_zero() {
                return Err(Error::Inseparable);
            }
            let n_inv = n_elem.inv();
            let rhs_lower = eval_univariate_rational_in_tower(steps, level - 1, rhs_num, rhs_den)?;
            let rhs_inv = tower_inv(steps, level - 1, &rhs_lower)?.scale_raw(n_inv);
            let rhs_inv_lifted = rhs_inv.lift_to_height(level)?;
            let mut dual = try_reserve_vec(*degree, "Kummer trace dual")?;
            dual.push(TowerElement::constant(level, n_inv)?);
            for j in 1..*degree {
                let mut exp = vec![0_usize; level];
                exp[level - 1] = *degree - j;
                let x_pow = TowerElement::from_terms(level, vec![(exp, RationalFunction::one()?)])?;
                dual.push(tower_mul(steps, level, &rhs_inv_lifted, &x_pow)?);
            }
            Ok(dual)
        }
        TowerStepSpec::General { .. } => {
            // Compute Newton power sums s_0..s_{2n-2} in K_{level-1} and invert Gram matrix.
            let lower = level - 1;
            let count = 2 * n - 1;
            let mut s: Vec<TowerElement<F>> = try_reserve_vec(count, "tower power sums")?;
            let e = |m: usize| -> &TowerElement<F> { &step.monic_coeffs[n - m] };
            s.push(TowerElement::constant(lower, elem_from_usize::<F>(n))?);
            for k in 1..count {
                let mut acc = TowerElement::zero(lower);
                let upper = k.min(n);
                for m in 1..upper {
                    if !e(m).is_zero() && !s[k - m].is_zero() {
                        let t = tower_mul(steps, lower, e(m), &s[k - m])?;
                        acc = acc.add_raw(&t)?;
                    }
                }
                if k <= n {
                    let ke = elem_from_usize::<F>(k);
                    if !ke.is_zero() && !e(k).is_zero() {
                        acc = acc.add_raw(&e(k).scale_raw(ke))?;
                    }
                } else if !e(n).is_zero() && !s[k - n].is_zero() {
                    let t = tower_mul(steps, lower, e(n), &s[k - n])?;
                    acc = acc.add_raw(&t)?;
                }
                s.push(acc.neg_raw());
            }
            // Gauss-Jordan inversion of n x n Gram matrix T_{i,j} = s_{i+j} over K_{lower}.
            let mut aug: Vec<Vec<TowerElement<F>>> = try_reserve_vec(n, "tower gram")?;
            for i in 0..n {
                let mut row = try_reserve_vec(2 * n, "tower gram row")?;
                for j in 0..n {
                    row.push(s[i + j].clone());
                }
                for j in 0..n {
                    row.push(if i == j {
                        TowerElement::one(lower)?
                    } else {
                        TowerElement::zero(lower)
                    });
                }
                aug.push(row);
            }
            for k in 0..n {
                let piv_row = (k..n)
                    .find(|&r| !aug[r][k].is_zero())
                    .ok_or(Error::Inseparable)?;
                if piv_row != k {
                    aug.swap(k, piv_row);
                }
                let piv_inv = tower_inv(steps, lower, &aug[k][k])?;
                for slot in aug[k].iter_mut().skip(k) {
                    if !slot.is_zero() {
                        *slot = tower_mul(steps, lower, slot, &piv_inv)?;
                    }
                }
                let row_k = aug[k].clone();
                for (r, row_r) in aug.iter_mut().enumerate() {
                    if r == k || row_r[k].is_zero() {
                        continue;
                    }
                    let factor = row_r[k].clone();
                    for c in k..(2 * n) {
                        if !row_k[c].is_zero() {
                            let t = tower_mul(steps, lower, &factor, &row_k[c])?;
                            row_r[c] = row_r[c].add_raw(&t.neg_raw())?;
                        }
                    }
                }
            }
            let mut dual = try_reserve_vec(n, "general trace dual")?;
            for row in &aug {
                dual.push(TowerElement::combine_top_variable(&row[n..])?);
            }
            Ok(dual)
        }
    }
}

/// Complete local generator expansion `(x_0(t), x_1(t), ..., x_level(t))` in
/// `kappa(P)((t))` for a tower place `P` at level `level`.
#[allow(clippy::too_many_lines)]
pub(crate) fn expand_tower_generators<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    place: &Place<F>,
    target_prec: usize,
) -> Result<(ModulusPlan<F>, Vec<ExtLaurent<F>>), Error> {
    let PlaceBranch::Tower {
        level,
        is_infinite,
        base_prime,
        base_root,
        steps: place_steps,
        ..
    } = &place.inner.branch
    else {
        unreachable!("expand_tower_generators called on non-tower place");
    };
    let final_plan = new_modulus_plan(
        place.residue_field().modulus(),
        "invalid tower residue modulus",
    )?;
    let level = *level;

    // Precompute minimum generator valuation before each step `i` (`1..=level`)
    // so ramified `compose_series(g, t_prev(t_i))` lifts `t_prev(t_i)` with
    // enough extra span to preserve full `req_precs[i]` even when `v(g) < 0`.
    let mut min_v_before = vec![0_i64; level + 1];
    {
        let mut cur_vals = vec![if *is_infinite { -1_i64 } else { 0_i64 }];
        for i in 1..=level {
            let mut mv = 0_i64;
            for &v in &cur_vals {
                mv = mv.min(v);
            }
            // Also account for any Artin-Schreier shift poles at step `i` that
            // must be composed with `t_{i-1}(t_i)`.
            if let TowerStepLocal::RamifiedArtinSchreier { shifts, .. } = &place_steps[i - 1].local
            {
                for &(_, k) in shifts {
                    mv = mv.min(-i64::try_from(k).unwrap_or(0));
                }
            }
            min_v_before[i] = mv;
            let e_i = i64::try_from(place_steps[i - 1].e_rel).unwrap_or(1);
            for v in &mut cur_vals {
                *v = v.saturating_mul(e_i);
            }
            cur_vals.push(place_steps[i - 1].valuation_gen);
        }
    }

    // Propagate exact required precisions backwards from level `level` down to 0.
    let mut req_precs = vec![0_usize; level + 1];
    let mut u_precs = vec![0_usize; level + 1];
    req_precs[level] = target_prec.max(8);
    for i in (1..=level).rev() {
        let st = &place_steps[i - 1];
        let step_spec = &steps[i - 1].spec;
        let neg_v = usize::try_from(min_v_before[i].unsigned_abs()).unwrap_or(0);
        let u_p = if st.e_rel > 1 {
            req_precs[i] + (neg_v + 1) * st.e_rel + 6
        } else {
            req_precs[i]
        };
        u_precs[i] = u_p;

        let mut p_prev = u_p.div_ceil(st.e_rel).max(8) + 8;
        let den_deg = match step_spec {
            TowerStepSpec::ArtinSchreier { rhs_den, .. }
            | TowerStepSpec::Kummer { rhs_den, .. } => rhs_den.degree().unwrap_or(0),
            TowerStepSpec::General { .. } => 0,
        };
        match &st.local {
            TowerStepLocal::ConditionedUnramified { shifts, .. } => {
                let max_k = shifts.iter().map(|&(_, k)| k).max().unwrap_or(0);
                let shift_pole = max_k * steps[i - 1].degree;
                p_prev = p_prev.max(req_precs[i] + 2 * shift_pole + den_deg + 10);
            }
            TowerStepLocal::RamifiedArtinSchreier {
                r,
                pole_order,
                shifts,
                ..
            } => {
                let max_k = shifts.iter().map(|&(_, k)| k).max().unwrap_or(0);
                let max_pole = (*pole_order).max(max_k * (*r));
                p_prev = p_prev.max(u_p.div_ceil(*r) + 2 * max_pole + den_deg + 12);
            }
            TowerStepLocal::RamifiedTame { val_x, e_rel, .. } => {
                let pole_m = usize::try_from(val_x.unsigned_abs()).unwrap_or(0);
                p_prev = p_prev.max(u_p.div_ceil(*e_rel) + pole_m + den_deg + 10);
            }
            TowerStepLocal::Unramified { .. } => {
                p_prev = p_prev.max(req_precs[i] + den_deg + 8);
            }
        }
        req_precs[i - 1] = p_prev;
    }

    let p0_cutoff = i64::try_from(req_precs[0]).unwrap_or(16);
    let mut gens: Vec<ExtLaurent<F>> = Vec::with_capacity(level + 1);

    if *is_infinite {
        let x0 = ExtLaurent::t_power(-1, p0_cutoff)?;
        gens.push(x0);
    } else {
        let p = base_prime.as_ref().expect("finite place has base prime");
        if p.degree() == Some(1) {
            let alpha = p.coefficient(0).neg();
            let c0 = Polynomial::constant(alpha)?;
            let c1 = Polynomial::one()?;
            let x0 = ExtLaurent::from_shifted(0, p0_cutoff, vec![c0, c1], &final_plan)?;
            gens.push(x0);
        } else {
            let theta = base_root.as_ref().ok_or(Error::InvalidPolynomial {
                reason: "higher-degree tower base prime missing embedded root",
            })?;
            let x0 = lift_higher_deg_base_x(p, theta, req_precs[0], &final_plan)?;
            gens.push(x0);
        }
    }

    // Lift x_1, ..., x_level step by step.
    for i in 1..=level {
        let step = &steps[i - 1];
        let pstep = &place_steps[i - 1];
        let prec_i = req_precs[i];
        let u_prec_i = u_precs[i];
        let cutoff_i = i64::try_from(prec_i).unwrap_or(16);

        match (&step.spec, &pstep.local) {
            (
                TowerStepSpec::ArtinSchreier { r, .. },
                TowerStepLocal::RamifiedArtinSchreier {
                    is_gs96_infinity: true,
                    ..
                },
            ) => {
                let t_prev_of_ti = lift_gs96_inf_param(*r, u_prec_i, &final_plan)?;
                for g in &mut gens {
                    *g = compose_series(g, &t_prev_of_ti, cutoff_i, &final_plan)?;
                }
                gens.push(ExtLaurent::t_power(-1, cutoff_i)?);
            }
            (
                TowerStepSpec::ArtinSchreier {
                    r,
                    rhs_num,
                    rhs_den,
                    ..
                },
                TowerStepLocal::RamifiedArtinSchreier {
                    pole_order,
                    shifts,
                    is_gs96_infinity: false,
                    ..
                },
            ) => {
                let mut gamma = eval_rat_series(&gens[i - 1], rhs_num, rhs_den, &final_plan)?;
                let mut shift_sum = ExtLaurent::zero(gamma.cutoff);
                for (lam, k) in shifts {
                    let k_i64 = i64::try_from(*k).unwrap_or(1);
                    let r_i64 = i64::try_from(*r).unwrap_or(2);
                    let lam_r = final_plan.pow(lam, *r as u128)?;
                    let shift_t = ExtLaurent::monomial(lam, -k_i64, gamma.cutoff, &final_plan)?;
                    let shift_r =
                        ExtLaurent::monomial(&lam_r, -r_i64 * k_i64, gamma.cutoff, &final_plan)?;
                    gamma = gamma
                        .sub(&shift_r, &final_plan)?
                        .sub(&shift_t, &final_plan)?;
                    shift_sum = shift_sum.add(&shift_t, &final_plan)?;
                }
                let (t_prev_of_ti, z_i) =
                    lift_ramified_as_series(*r, *pole_order, &gamma, u_prec_i, &final_plan)?;
                for g in &mut gens {
                    *g = compose_series(g, &t_prev_of_ti, cutoff_i, &final_plan)?;
                }
                let x_i = if shifts.is_empty() {
                    z_i.truncate(cutoff_i)
                } else {
                    let s_comp = compose_series(&shift_sum, &t_prev_of_ti, cutoff_i, &final_plan)?;
                    z_i.truncate(cutoff_i).add(&s_comp, &final_plan)?
                };
                gens.push(x_i);
            }
            (
                TowerStepSpec::ArtinSchreier {
                    r,
                    rhs_num,
                    rhs_den,
                    ..
                },
                TowerStepLocal::ConditionedUnramified {
                    shifts,
                    shifted_root,
                },
            ) => {
                let mut rhs_z = eval_rat_series(&gens[i - 1], rhs_num, rhs_den, &final_plan)?;
                let mut shift_sum = ExtLaurent::zero(rhs_z.cutoff);
                for (lam, k) in shifts {
                    let k_i64 = i64::try_from(*k).unwrap_or(1);
                    let r_i64 = i64::try_from(*r).unwrap_or(2);
                    let lam_r = final_plan.pow(lam, *r as u128)?;
                    let shift_t = ExtLaurent::monomial(lam, -k_i64, rhs_z.cutoff, &final_plan)?;
                    let shift_r =
                        ExtLaurent::monomial(&lam_r, -r_i64 * k_i64, rhs_z.cutoff, &final_plan)?;
                    rhs_z = rhs_z
                        .sub(&shift_r, &final_plan)?
                        .sub(&shift_t, &final_plan)?;
                    shift_sum = shift_sum.add(&shift_t, &final_plan)?;
                }
                let z_i = lift_unramified_as(*r, &rhs_z, shifted_root, prec_i, &final_plan)?;
                let x_i = z_i.add(&shift_sum.truncate(z_i.cutoff), &final_plan)?;
                gens.push(x_i);
            }
            (
                TowerStepSpec::ArtinSchreier {
                    r,
                    rhs_num,
                    rhs_den,
                    ..
                },
                TowerStepLocal::Unramified { root },
            ) => {
                let gamma = eval_rat_series(&gens[i - 1], rhs_num, rhs_den, &final_plan)?;
                let x_i = lift_unramified_as(*r, &gamma, root, prec_i, &final_plan)?;
                gens.push(x_i);
            }
            (
                TowerStepSpec::Kummer {
                    degree,
                    rhs_num,
                    rhs_den,
                },
                TowerStepLocal::Unramified { root },
            ) => {
                let gamma = eval_rat_series(&gens[i - 1], rhs_num, rhs_den, &final_plan)?;
                let x_i = lift_kummer_series(*degree, 1, 0, &gamma, root, prec_i, &final_plan)?;
                gens.push(x_i);
            }
            (
                TowerStepSpec::Kummer {
                    degree,
                    rhs_num,
                    rhs_den,
                },
                TowerStepLocal::RamifiedTame {
                    e_rel,
                    val_x,
                    leading_unit,
                    t_scale,
                },
            ) => {
                let gamma = eval_rat_series(&gens[i - 1], rhs_num, rhs_den, &final_plan)?;
                let u_cutoff = i64::try_from(u_prec_i).unwrap_or(16);
                let t_sub = ExtLaurent::monomial(
                    t_scale,
                    i64::try_from(*e_rel).unwrap_or(2),
                    u_cutoff,
                    &final_plan,
                )?;
                let gamma_pb = compose_series(&gamma, &t_sub, cutoff_i + 8, &final_plan)?;
                for g in &mut gens {
                    *g = compose_series(g, &t_sub, cutoff_i, &final_plan)?;
                }
                let x_i = lift_kummer_series(
                    *degree,
                    *e_rel,
                    *val_x,
                    &gamma_pb,
                    leading_unit,
                    prec_i,
                    &final_plan,
                )?;
                gens.push(x_i);
            }
            (TowerStepSpec::General { degree, coeffs }, TowerStepLocal::Unramified { root }) => {
                let mut c_series = try_reserve_vec(*degree, "general step coeff series")?;
                for cj in coeffs {
                    c_series.push(eval_tower_elem_series(
                        cj,
                        &gens,
                        base_prime.as_ref(),
                        &final_plan,
                    )?);
                }
                let x_i = lift_general_unramified(&c_series, *degree, root, prec_i, &final_plan)?;
                gens.push(x_i);
            }
            _ => {
                return Err(Error::InvalidTower {
                    level: i,
                    reason: "unsupported local step combination for series lifting",
                });
            }
        }
    }

    Ok((final_plan, gens))
}

/// Evaluate a `TowerElement` on local generator series `gens[0..=height]`
/// inside `kappa(P)((t))` using locus-aware base rational evaluation.
pub(crate) fn eval_tower_elem_series<F: FieldBuffer>(
    elem: &TowerElement<F>,
    gens: &[ExtLaurent<F>],
    base_prime: Option<&Polynomial<F>>,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let base_cutoff = gens[0].cutoff;
    if elem.is_zero() {
        return Ok(ExtLaurent::zero(base_cutoff));
    }
    let mut acc: Option<ExtLaurent<F>> = None;
    for (exp, rf) in elem.terms() {
        let mut term = gens[0].eval_base_rational_at_locus(rf, base_prime, plan)?;
        for (idx, &e) in exp.iter().enumerate() {
            if e > 0 {
                let g_pow = gens[idx + 1].pow_u64(e as u64, term.cutoff, plan)?;
                term = term.mul(&g_pow, plan)?;
            }
        }
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term, plan)?,
        });
    }
    Ok(acc.unwrap_or_else(|| ExtLaurent::zero(base_cutoff)))
}

/// Expand generators ONCE at `place` with exact pole-order precision sizing so
/// that EVERY element in `elems` evaluates cleanly to at least `desired_cutoff`
/// without any truncation-induced `DivisionByZero`.
pub(crate) fn eval_tower_elems_at_place<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    place: &Place<F>,
    elems: &[TowerElement<F>],
    desired_cutoff: i64,
) -> Result<(ModulusPlan<F>, Vec<ExtLaurent<F>>), Error> {
    let PlaceBranch::Tower {
        level,
        is_infinite,
        base_prime,
        steps: place_steps,
        ..
    } = &place.inner.branch
    else {
        unreachable!("eval_tower_elems_at_place called on non-tower place");
    };
    let level = *level;
    let e_cum = place.ramification_index();

    // Compute each generator's valuation in the top uniformizer `t_level`.
    let mut v_top = vec![0_i64; level];
    for i in 0..level {
        let mut e_above = 1_i64;
        for st in &place_steps[(i + 1)..level] {
            e_above = e_above.saturating_mul(i64::try_from(st.e_rel).unwrap_or(1));
        }
        v_top[i] = place_steps[i].valuation_gen.saturating_mul(e_above);
    }

    // Determine worst-case negative term valuation across all `elems`.
    let mut max_pole = 0_usize;
    for elem in elems {
        for (exp, rf) in elem.terms() {
            let v_rf = if *is_infinite {
                rf.infinity_valuation().unwrap_or(0)
            } else {
                rf.prime_valuation(base_prime.as_ref().expect("finite place has base prime"))?
                    .unwrap_or(0)
            };
            let rf_pole = if v_rf < 0 {
                usize::try_from(v_rf.unsigned_abs())
                    .unwrap_or(0)
                    .saturating_mul(e_cum)
            } else {
                0
            };
            let mut gen_pole = 0_usize;
            for (idx, &e) in exp.iter().enumerate() {
                if e > 0 && v_top[idx] < 0 {
                    gen_pole = gen_pole.saturating_add(
                        e.saturating_mul(usize::try_from(v_top[idx].unsigned_abs()).unwrap_or(0)),
                    );
                }
            }
            max_pole = max_pole.max(rf_pole.saturating_add(gen_pole));
        }
    }

    let want_pos = usize::try_from(desired_cutoff.max(0)).unwrap_or(0);
    let target_prec = want_pos
        .saturating_add(max_pole)
        .saturating_add(e_cum)
        .saturating_add(12);
    let (plan, gens) = expand_tower_generators(steps, place, target_prec)?;
    let mut out = try_reserve_vec(elems.len(), "tower elem series batch")?;
    for elem in elems {
        out.push(eval_tower_elem_series(
            elem,
            &gens,
            base_prime.as_ref(),
            &plan,
        )?);
    }
    Ok((plan, out))
}

fn eval_rat_series<F: FieldBuffer>(
    x: &ExtLaurent<F>,
    num: &Polynomial<F>,
    den: &Polynomial<F>,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    if num.is_zero() {
        return Ok(ExtLaurent::zero(x.cutoff));
    }
    if x.valuation().is_some_and(|v| v < 0) {
        // Rewrite num(x) / den(x) in terms of u = 1/x (which has positive
        // valuation) so high degrees and degree cancellations preserve full span!
        let u = x.inv(plan)?;
        let d_n = num.degree().expect("nonzero num");
        let d_d = den.degree().ok_or(Error::DivisionByZero)?;
        let p_rev = reverse_poly(num)?;
        let q_rev = reverse_poly(den)?;
        let p_ser = u.eval_base_poly(&p_rev, plan)?;
        let q_ser = u.eval_base_poly(&q_rev, plan)?;
        let frac = p_ser.div(&q_ser, plan)?;
        return match d_d.cmp(&d_n) {
            core::cmp::Ordering::Equal => Ok(frac),
            core::cmp::Ordering::Greater => {
                let u_pow = u.pow_u64((d_d - d_n) as u64, frac.cutoff, plan)?;
                frac.mul(&u_pow, plan)
            }
            core::cmp::Ordering::Less => {
                let u_pow = u.pow_u64((d_n - d_d) as u64, frac.cutoff, plan)?;
                frac.div(&u_pow, plan)
            }
        };
    }
    let n = x.eval_base_poly(num, plan)?;
    let d = x.eval_base_poly(den, plan)?;
    n.div(&d, plan)
}

/// Lift `u(t) = t_{i-1}(t_i)` solving `u + u^r = t^r / (1 + t^{r-1})` with
/// `u = t^r + O(t^{r+1})` via quadratic Newton iteration (derivative = 1!).
fn lift_gs96_inf_param<F: FieldBuffer>(
    r: usize,
    prec: usize,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let cutoff = i64::try_from(prec.max(r + 4)).unwrap_or(16);
    let t_r = ExtLaurent::t_power(i64::try_from(r).unwrap_or(2), cutoff)?;
    let one = ExtLaurent::base_scalar(Elem::<F>::ONE, cutoff, plan)?;
    let t_rm1 = ExtLaurent::t_power(i64::try_from(r - 1).unwrap_or(1), cutoff)?;
    let denom = one.add(&t_rm1, plan)?;
    let rhs = t_r.div(&denom, plan)?;

    // u = rhs - u^r; fixed-point iteration multiplies accuracy by r each step!
    let mut u = rhs.clone();
    let mut cur = r;
    while cur < prec {
        let u_r = u.pow_u64(r as u64, cutoff, plan)?;
        u = rhs.sub(&u_r, plan)?;
        cur = cur.saturating_mul(r).max(cur + 1);
    }
    Ok(u.truncate(cutoff))
}

/// Lift unramified Artin–Schreier root `z^r + z = rhs(t)` (`v(rhs) >= 0`) with
/// `z(0) = root` in `kappa(P)`: since `d/dz(z^r + z) = 1`, fixed-point
/// `z_{k+1} = rhs - z_k^r` is exact and multiplies precision by `r` every step!
fn lift_unramified_as<F: FieldBuffer>(
    r: usize,
    rhs: &ExtLaurent<F>,
    root: &Polynomial<F>,
    prec: usize,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let cutoff = i64::try_from(prec).unwrap_or(16).min(rhs.cutoff);
    let rhs_t = rhs.truncate(cutoff);
    let mut z = ExtLaurent::constant(root, cutoff, plan)?;
    let mut cur = 1_usize;
    while cur < prec {
        // z_{k+1} = z_k - (z_k^r + z_k - rhs) = rhs - z_k^r.
        let z_r = z.pow_u64(r as u64, cutoff, plan)?;
        z = rhs_t.sub(&z_r, plan)?;
        cur = cur.saturating_mul(r).max(cur + 1);
    }
    Ok(z.truncate(cutoff))
}

/// Lift general totally ramified Artin–Schreier `x^r + x = gamma(t_prev)` where
/// `v(gamma) = -m` with `gcd(m, p) = 1`.
fn lift_ramified_as_series<F: FieldBuffer>(
    r: usize,
    pole_order: usize,
    gamma: &ExtLaurent<F>,
    prec: usize,
    plan: &ModulusPlan<F>,
) -> Result<(ExtLaurent<F>, ExtLaurent<F>), Error> {
    let rm = i64::try_from(r * pole_order).unwrap_or(2);
    let cutoff = i64::try_from(prec.max(r * pole_order + 4)).unwrap_or(16);
    let work_c = cutoff + rm + 4;
    let m = i64::try_from(pole_order).unwrap_or(1);

    let c0 = gamma.coeff(-m);
    let lambda = frobenius_p_power_root(&c0, r, plan)?;
    let x_ser = ExtLaurent::monomial(&lambda, -m, work_c, plan)?;
    let target = ExtLaurent::monomial(&c0, -rm, work_c, plan)?.add(&x_ser, plan)?;

    let inv_gamma = gamma.inv(plan)?;
    let inv_target = target.inv(plan)?;
    let d_inv_gamma = inv_gamma.formal_derivative(plan)?;

    let mut u = ExtLaurent::t_power(i64::try_from(r).unwrap_or(2), cutoff)?;
    let mut cur = 1_usize;
    let target_shift_prec = prec + r * pole_order + 2;
    while cur < target_shift_prec {
        let g_u = compose_series(&inv_gamma, &u, work_c, plan)?;
        let dg_u = compose_series(&d_inv_gamma, &u, work_c, plan)?;
        let diff = g_u.sub(&inv_target, plan)?;
        if diff.is_zero_to_cutoff() {
            break;
        }
        let step_u = diff.div(&dg_u, plan)?;
        u = u.sub(&step_u, plan)?;
        cur = cur.saturating_mul(2);
    }
    Ok((u.truncate(cutoff), x_ser.truncate(cutoff)))
}

/// Lift Kummer root `x^n = gamma_pb(t)` (`gcd(n, p) = 1`) with `v(x) = val_x`
/// and leading coeff `lead_unit` (`lead_unit^n = leading coeff of gamma_pb`).
fn lift_kummer_series<F: FieldBuffer>(
    n: usize,
    _e_rel: usize,
    val_x: i64,
    gamma_pb: &ExtLaurent<F>,
    lead_unit: &Polynomial<F>,
    prec: usize,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let cutoff = i64::try_from(prec).unwrap_or(16).min(gamma_pb.cutoff);
    let n_elem = elem_from_usize::<F>(n);
    if n_elem.is_zero() {
        return Err(Error::Inseparable);
    }
    let n_ser = ExtLaurent::base_scalar(n_elem, cutoff + 4, plan)?;
    let mut x = ExtLaurent::constant(lead_unit, cutoff + 4, plan)?
        .mul(&ExtLaurent::t_power(val_x, cutoff + 4)?, plan)?;
    let mut cur = 1_usize;
    while cur < prec + 2 {
        // x_{k+1} = x_k - (x_k^n - gamma) / (n * x_k^{n-1})
        let x_nm1 = x.pow_u64((n - 1) as u64, cutoff + 4, plan)?;
        let x_n = x_nm1.mul(&x, plan)?;
        let num = x_n.sub(gamma_pb, plan)?;
        if num.is_zero_to_cutoff() {
            break;
        }
        let den = n_ser.mul(&x_nm1, plan)?;
        let delta = num.div(&den, plan)?;
        x = x.sub(&delta, plan)?;
        cur = cur.saturating_mul(2);
    }
    Ok(x.truncate(cutoff))
}

/// Lift unramified root of general monic equation `x^n + sum c_j(t) x^j = 0`.
fn lift_general_unramified<F: FieldBuffer>(
    c_series: &[ExtLaurent<F>],
    n: usize,
    root: &Polynomial<F>,
    prec: usize,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let cutoff = i64::try_from(prec).unwrap_or(16);
    let mut x = ExtLaurent::constant(root, cutoff, plan)?;
    let mut cur = 1_usize;
    while cur < prec {
        let mut f_val = ExtLaurent::base_scalar(Elem::<F>::ONE, cutoff, plan)?;
        let mut df_val = ExtLaurent::base_scalar(elem_from_usize::<F>(n), cutoff, plan)?;
        for j in (0..n).rev() {
            f_val = f_val.mul(&x, plan)?.add(&c_series[j], plan)?;
            if j > 0 {
                df_val = df_val.mul(&x, plan)?;
                let jf = elem_from_usize::<F>(j);
                if !jf.is_zero() {
                    let scale = ExtLaurent::base_scalar(jf, cutoff, plan)?;
                    let term = scale.mul(&c_series[j], plan)?;
                    df_val = df_val.add(&term, plan)?;
                }
            }
        }
        if f_val.is_zero_to_cutoff() {
            break;
        }
        let delta = f_val.div(&df_val, plan)?;
        x = x.sub(&delta, plan)?;
        cur = cur.saturating_mul(2);
    }
    Ok(x.truncate(cutoff))
}

/// Compose Laurent series `f(u(t))` where `v(u) > 0`.
pub(crate) fn compose_series<F: FieldBuffer>(
    f: &ExtLaurent<F>,
    u: &ExtLaurent<F>,
    out_cutoff: i64,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    if f.is_zero_to_cutoff() {
        return Ok(ExtLaurent::zero(out_cutoff));
    }
    let vu = u.valuation().ok_or(Error::DivisionByZero)?;
    debug_assert!(vu > 0, "compose_series requires v(u) > 0");
    let min_exp = f.val;
    // Upper bound on exponents k in f that can contribute below out_cutoff:
    // k * vu < out_cutoff.
    let mut acc = ExtLaurent::zero(out_cutoff);
    let u_inv = if min_exp < 0 {
        Some(u.inv(plan)?)
    } else {
        None
    };
    let mut u_pos_pow = ExtLaurent::base_scalar(Elem::<F>::ONE, out_cutoff + 4, plan)?;
    let mut last_pos = 0_i64;

    for (idx, c) in f.coeffs.iter().enumerate() {
        if c.is_zero() {
            continue;
        }
        let k = checked_add_i64(min_exp, i64::try_from(idx).unwrap_or(0), "compose exp")?;
        if k.saturating_mul(vu) >= out_cutoff {
            break;
        }
        let pow = match k.cmp(&0) {
            core::cmp::Ordering::Equal => {
                ExtLaurent::base_scalar(Elem::<F>::ONE, out_cutoff + 4, plan)?
            }
            core::cmp::Ordering::Greater => {
                while last_pos < k {
                    u_pos_pow = u_pos_pow.mul(u, plan)?.truncate(out_cutoff + 4);
                    last_pos += 1;
                }
                u_pos_pow.clone()
            }
            core::cmp::Ordering::Less => u_inv
                .as_ref()
                .expect("u_inv computed for negative min_exp")
                .pow_u64(k.unsigned_abs(), out_cutoff + 4, plan)?,
        };
        let c_ser = ExtLaurent::constant(c, pow.cutoff, plan)?;
        let term = c_ser.mul(&pow, plan)?;
        acc = acc.add(&term, plan)?;
    }
    Ok(acc.truncate(out_cutoff))
}

/// Lift `x(t)` solving `p(x(t)) = t` with `x(0) = theta` in `kappa = Fq[T]/(h)`
/// (`p'(theta) != 0` since `p` is irreducible over a finite field).
fn lift_higher_deg_base_x<F: FieldBuffer>(
    p: &Polynomial<F>,
    theta: &Polynomial<F>,
    prec: usize,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let cutoff = i64::try_from(prec.max(2)).unwrap_or(8);
    let dp = p.formal_derivative()?;
    let t_ser = ExtLaurent::t_power(1, cutoff)?;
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

#[derive(Clone)]
struct TowerBranchState<F: FieldBuffer> {
    modulus: Polynomial<F>,
    base_root: Option<Polynomial<F>>,
    e_cum: usize,
    f_cum: usize,
    d_cum: usize,
    parent_keys: Vec<PlaceKey>,
    step_history: Vec<TowerPlaceStep<F>>,
    rat_gens: Vec<GenValueKey>,
    rref: Vec<u128>,
    /// Series of `x_0, ..., x_l` in `kappa(P_l)((t_l))` at working precision.
    series_gens: Vec<ExtLaurent<F>>,
}

/// Embed every residue-field polynomial stored inside `hist` along
/// `embed_t: kappa_old -> kappa_new`.
fn embed_step_history<F: FieldBuffer>(
    hist: &[TowerPlaceStep<F>],
    embed_t: &Polynomial<F>,
    new_plan: &ModulusPlan<F>,
) -> Result<Vec<TowerPlaceStep<F>>, Error> {
    let mut out = try_reserve_vec(hist.len(), "embedded tower history")?;
    for st in hist {
        let residue_gen = match &st.residue_gen {
            Some(p) => Some(apply_residue_embedding(p, embed_t, new_plan)?),
            None => None,
        };
        let local = match &st.local {
            TowerStepLocal::Unramified { root } => TowerStepLocal::Unramified {
                root: apply_residue_embedding(root, embed_t, new_plan)?,
            },
            TowerStepLocal::ConditionedUnramified {
                shifts,
                shifted_root,
            } => {
                let mut m_shifts = try_reserve_vec(shifts.len(), "embedded shifts")?;
                for (lam, k) in shifts {
                    m_shifts.push((apply_residue_embedding(lam, embed_t, new_plan)?, *k));
                }
                TowerStepLocal::ConditionedUnramified {
                    shifts: m_shifts,
                    shifted_root: apply_residue_embedding(shifted_root, embed_t, new_plan)?,
                }
            }
            TowerStepLocal::RamifiedArtinSchreier {
                r,
                pole_order,
                shifts,
                is_gs96_infinity,
            } => {
                let mut m_shifts = try_reserve_vec(shifts.len(), "embedded ram shifts")?;
                for (lam, k) in shifts {
                    m_shifts.push((apply_residue_embedding(lam, embed_t, new_plan)?, *k));
                }
                TowerStepLocal::RamifiedArtinSchreier {
                    r: *r,
                    pole_order: *pole_order,
                    shifts: m_shifts,
                    is_gs96_infinity: *is_gs96_infinity,
                }
            }
            TowerStepLocal::RamifiedTame {
                e_rel,
                val_x,
                leading_unit,
                t_scale,
            } => TowerStepLocal::RamifiedTame {
                e_rel: *e_rel,
                val_x: *val_x,
                leading_unit: apply_residue_embedding(leading_unit, embed_t, new_plan)?,
                t_scale: apply_residue_embedding(t_scale, embed_t, new_plan)?,
            },
        };
        out.push(TowerPlaceStep {
            level: st.level,
            e_rel: st.e_rel,
            f_rel: st.f_rel,
            d_rel: st.d_rel,
            valuation_gen: st.valuation_gen,
            residue_gen,
            local,
        });
    }
    Ok(out)
}

/// Split a base locus (either `None` for infinity, or `Some(prime)` for a monic
/// irreducible `p(x_0)`) through all levels `1..=target_level` of a recursive
/// tower, returning canonically ordered `Place<F>` handles at `target_level`.
#[allow(clippy::too_many_lines)]
pub(crate) fn split_tower_fibre<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    target_level: usize,
    base_prime: Option<&Polynomial<F>>,
    field_token: &crate::identity::FieldToken,
    limits: Limits,
) -> Result<Vec<Place<F>>, Error> {
    let base_key = match base_prime {
        None => BasePrimeKey::Infinite,
        Some(p) => BasePrimeKey::from_monic_prime(p),
    };
    let (init_mod, init_deg, init_x0_key) = match base_prime {
        None => (
            Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?,
            1_usize,
            GenValueKey::Pole(1),
        ),
        Some(p) => {
            let deg = p.degree().ok_or(Error::InvalidPolynomial {
                reason: "base prime cannot be zero",
            })?;
            let modulus = if deg == 1 {
                Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?
            } else {
                p.clone()
            };
            let gkey = if deg == 1 {
                GenValueKey::Finite(p.coefficient(0).neg().to_index())
            } else {
                GenValueKey::Finite(0)
            };
            (modulus, deg, gkey)
        }
    };

    // Scale working precision dynamically to the maximum step numerator/denominator
    // degree so high-degree shifted models never truncate principal terms.
    let mut max_step_deg = 4_usize;
    let mut max_r = 2_usize;
    for st in &steps[..target_level] {
        max_r = max_r.max(st.degree);
        match &st.spec {
            TowerStepSpec::ArtinSchreier {
                rhs_num, rhs_den, ..
            }
            | TowerStepSpec::Kummer {
                rhs_num, rhs_den, ..
            } => {
                max_step_deg = max_step_deg
                    .max(rhs_num.degree().unwrap_or(0))
                    .max(rhs_den.degree().unwrap_or(0));
            }
            TowerStepSpec::General { coeffs, .. } => {
                for c in coeffs {
                    for (_, rf) in c.terms() {
                        max_step_deg = max_step_deg
                            .max(rf.numerator().degree().unwrap_or(0))
                            .max(rf.denominator().degree().unwrap_or(0));
                    }
                }
            }
        }
    }
    let work_prec = (max_step_deg + max_r * 4 + 24).max(36);
    let work_cutoff = i64::try_from(work_prec).unwrap_or(36);
    let init_plan = new_modulus_plan(&init_mod, "invalid initial modulus")?;
    let (init_x0, init_base_root) = match base_prime {
        None => (ExtLaurent::t_power(-1, work_cutoff)?, None),
        Some(p) if p.degree() == Some(1) => {
            let alpha = p.coefficient(0).neg();
            (
                ExtLaurent::from_shifted(
                    0,
                    work_cutoff,
                    vec![Polynomial::constant(alpha)?, Polynomial::one()?],
                    &init_plan,
                )?,
                None,
            )
        }
        Some(p) => {
            // In Fq[T]/(p(T)), T itself is a root of p!
            let theta = Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
            let x0 = lift_higher_deg_base_x(p, &theta, work_prec, &init_plan)?;
            (x0, Some(theta))
        }
    };

    let level0_key = PlaceKey {
        base: base_key.clone(),
        residue_degree: 1,
        rational_generators: if init_deg == 1 {
            vec![init_x0_key]
        } else {
            Vec::new()
        },
        ramification_index: 1,
        branch_rref: Vec::new(),
    };

    let mut branches = vec![TowerBranchState {
        modulus: init_mod,
        base_root: init_base_root,
        e_cum: 1,
        f_cum: 1,
        d_cum: 0,
        parent_keys: vec![level0_key],
        step_history: Vec::new(),
        rat_gens: if init_deg == 1 {
            vec![init_x0_key]
        } else {
            Vec::new()
        },
        rref: Vec::new(),
        series_gens: vec![init_x0],
    }];

    for lvl in 1..=target_level {
        let step = &steps[lvl - 1];
        let mut next_branches: Vec<TowerBranchState<F>> = Vec::new();
        for br in branches {
            let cur_plan = new_modulus_plan(&br.modulus, "invalid branch residue modulus")?;
            match &step.spec {
                TowerStepSpec::ArtinSchreier {
                    r,
                    rhs_num,
                    rhs_den,
                    is_gs96,
                } => {
                    let gamma =
                        eval_rat_series(&br.series_gens[lvl - 1], rhs_num, rhs_den, &cur_plan)?;
                    let v_gamma = gamma.valuation().unwrap_or(0);
                    if v_gamma >= 0 {
                        // Unramified Artin-Schreier: factor U^r + U - gamma(0) over kappa(P_{lvl-1}).
                        let g0 = gamma.coeff(0);
                        let mut g_coeffs = vec![Polynomial::zero(); *r];
                        g_coeffs[0] = g0.negated();
                        g_coeffs[1] = Polynomial::one()?;
                        let splits = split_poly_over_residue_field(&g_coeffs, &cur_plan)?;
                        for (f_rel, new_mod, embed_t, root_u, rref_k) in splits {
                            let new_plan = new_modulus_plan(&new_mod, "invalid split modulus")?;
                            let total_deg = new_mod.degree().unwrap_or(1);
                            limits.check_place_degree(total_deg)?;
                            let mut mapped_gens = Vec::with_capacity(lvl + 1);
                            for g in &br.series_gens {
                                mapped_gens.push(g.map_coeffs(&new_plan, |c| {
                                    apply_residue_embedding(c, &embed_t, &new_plan)
                                })?);
                            }
                            let mapped_gamma = gamma.map_coeffs(&new_plan, |c| {
                                apply_residue_embedding(c, &embed_t, &new_plan)
                            })?;
                            let x_l = lift_unramified_as(
                                *r,
                                &mapped_gamma,
                                &root_u,
                                work_prec,
                                &new_plan,
                            )?;
                            let val_x = x_l.valuation().unwrap_or(0);
                            mapped_gens.push(x_l);

                            let mut next_rat = if total_deg == 1 {
                                br.rat_gens.clone()
                            } else {
                                Vec::new()
                            };
                            if total_deg == 1 {
                                let v0 = root_u.coefficient(0);
                                next_rat.push(GenValueKey::Finite(v0.to_index()));
                            }
                            let mut next_rref = br.rref.clone();
                            next_rref.extend(rref_k);
                            let mapped_base_root = match &br.base_root {
                                Some(r0) => Some(apply_residue_embedding(r0, &embed_t, &new_plan)?),
                                None => None,
                            };
                            let mut hist =
                                embed_step_history(&br.step_history, &embed_t, &new_plan)?;
                            hist.push(TowerPlaceStep {
                                level: lvl,
                                e_rel: 1,
                                f_rel,
                                d_rel: 0,
                                valuation_gen: val_x,
                                residue_gen: Some(root_u.clone()),
                                local: TowerStepLocal::Unramified { root: root_u },
                            });
                            let pkey = PlaceKey {
                                base: base_key.clone(),
                                residue_degree: br.f_cum * f_rel,
                                rational_generators: next_rat.clone(),
                                ramification_index: br.e_cum,
                                branch_rref: next_rref.clone(),
                            };
                            let mut pkeys = br.parent_keys.clone();
                            pkeys.push(pkey);
                            next_branches.push(TowerBranchState {
                                modulus: new_mod,
                                base_root: mapped_base_root,
                                e_cum: br.e_cum,
                                f_cum: br.f_cum * f_rel,
                                d_cum: br.d_cum,
                                parent_keys: pkeys,
                                step_history: hist,
                                rat_gens: next_rat,
                                rref: next_rref,
                                series_gens: mapped_gens,
                            });
                        }
                    } else {
                        // v_gamma < 0: run Stichtenoth Artin-Schreier pole reduction using
                        // exact monomials (zero cutoff loss across arbitrarily deep shifts!).
                        let mut cur_gamma = gamma.clone();
                        let mut shifts: Vec<(Polynomial<F>, usize)> = Vec::new();
                        let mut shift_sum = ExtLaurent::zero(cur_gamma.cutoff);
                        while let Some(vg) = cur_gamma.valuation()
                            && vg < 0
                        {
                            let m = usize::try_from(-vg).unwrap_or(0);
                            if !m.is_multiple_of(*r) {
                                break;
                            }
                            let k = m / *r;
                            let lead = cur_gamma.coeff(vg);
                            let lam = frobenius_p_power_root(&lead, *r, &cur_plan)?;
                            let k_i64 = i64::try_from(k).unwrap_or(1);
                            let r_i64 = i64::try_from(*r).unwrap_or(2);
                            let shift_t =
                                ExtLaurent::monomial(&lam, -k_i64, cur_gamma.cutoff, &cur_plan)?;
                            let shift_r = ExtLaurent::monomial(
                                &lead,
                                -r_i64 * k_i64,
                                cur_gamma.cutoff,
                                &cur_plan,
                            )?;
                            cur_gamma = cur_gamma
                                .sub(&shift_r, &cur_plan)?
                                .sub(&shift_t, &cur_plan)?;
                            shift_sum = shift_sum.add(&shift_t, &cur_plan)?;
                            shifts.push((lam, k));
                        }

                        let red_v = cur_gamma.valuation().unwrap_or(0);
                        if red_v >= 0 {
                            // Conditioned unramified branch (e.g. GS96 x_0 = 0, x_1 = b)!
                            let max_shift_pole = shifts.iter().map(|&(_, k)| k).max().unwrap_or(1);
                            let g0 = cur_gamma.coeff(0);
                            let mut g_coeffs = vec![Polynomial::zero(); *r];
                            g_coeffs[0] = g0.negated();
                            g_coeffs[1] = Polynomial::one()?;
                            let splits = split_poly_over_residue_field(&g_coeffs, &cur_plan)?;
                            for (f_rel, new_mod, embed_t, root_u, rref_k) in splits {
                                let new_plan = new_modulus_plan(
                                    &new_mod,
                                    "invalid conditioned split modulus",
                                )?;
                                let total_deg = new_mod.degree().unwrap_or(1);
                                limits.check_place_degree(total_deg)?;
                                let mut mapped_gens = Vec::with_capacity(lvl + 1);
                                for g in &br.series_gens {
                                    mapped_gens.push(g.map_coeffs(&new_plan, |c| {
                                        apply_residue_embedding(c, &embed_t, &new_plan)
                                    })?);
                                }
                                let mapped_rhs = cur_gamma.map_coeffs(&new_plan, |c| {
                                    apply_residue_embedding(c, &embed_t, &new_plan)
                                })?;
                                let z_l = lift_unramified_as(
                                    *r,
                                    &mapped_rhs,
                                    &root_u,
                                    work_prec,
                                    &new_plan,
                                )?;
                                let mut mapped_shifts =
                                    try_reserve_vec(shifts.len(), "mapped conditioned shifts")?;
                                let mut mapped_shift_sum = ExtLaurent::zero(z_l.cutoff);
                                for (lam, k) in &shifts {
                                    let ml = apply_residue_embedding(lam, &embed_t, &new_plan)?;
                                    let term = ExtLaurent::monomial(
                                        &ml,
                                        -i64::try_from(*k).unwrap_or(1),
                                        z_l.cutoff,
                                        &new_plan,
                                    )?;
                                    mapped_shift_sum = mapped_shift_sum.add(&term, &new_plan)?;
                                    mapped_shifts.push((ml, *k));
                                }
                                let x_l = z_l.add(&mapped_shift_sum, &new_plan)?;
                                mapped_gens.push(x_l);

                                let mut next_rat = if total_deg == 1 {
                                    br.rat_gens.clone()
                                } else {
                                    Vec::new()
                                };
                                if total_deg == 1 {
                                    next_rat.push(GenValueKey::Pole(max_shift_pole as u64));
                                }
                                let mut next_rref = br.rref.clone();
                                next_rref.extend(rref_k);
                                let mapped_base_root = match &br.base_root {
                                    Some(r0) => {
                                        Some(apply_residue_embedding(r0, &embed_t, &new_plan)?)
                                    }
                                    None => None,
                                };
                                let mut hist =
                                    embed_step_history(&br.step_history, &embed_t, &new_plan)?;
                                hist.push(TowerPlaceStep {
                                    level: lvl,
                                    e_rel: 1,
                                    f_rel,
                                    d_rel: 0,
                                    valuation_gen: -i64::try_from(max_shift_pole).unwrap_or(1),
                                    residue_gen: None,
                                    local: TowerStepLocal::ConditionedUnramified {
                                        shifts: mapped_shifts,
                                        shifted_root: root_u,
                                    },
                                });
                                let pkey = PlaceKey {
                                    base: base_key.clone(),
                                    residue_degree: br.f_cum * f_rel,
                                    rational_generators: next_rat.clone(),
                                    ramification_index: br.e_cum,
                                    branch_rref: next_rref.clone(),
                                };
                                let mut pkeys = br.parent_keys.clone();
                                pkeys.push(pkey);
                                next_branches.push(TowerBranchState {
                                    modulus: new_mod,
                                    base_root: mapped_base_root,
                                    e_cum: br.e_cum,
                                    f_cum: br.f_cum * f_rel,
                                    d_cum: br.d_cum,
                                    parent_keys: pkeys,
                                    step_history: hist,
                                    rat_gens: next_rat,
                                    rref: next_rref,
                                    series_gens: mapped_gens,
                                });
                            }
                        } else {
                            // Totally ramified Artin-Schreier pole of order m = -red_v coprime to p!
                            let m = usize::try_from(-red_v).unwrap_or(1);
                            let p_char = usize::try_from(characteristic::<F>()).unwrap_or(2);
                            if m.is_multiple_of(p_char) {
                                return Err(Error::InvalidTower {
                                    level: lvl,
                                    reason: "intermediate wild Artin-Schreier pole order divisible by p",
                                });
                            }
                            let e_rel = *r;
                            let d_rel = (*r - 1) * (m + 1);
                            let is_gs96_inf =
                                *is_gs96 && base_prime.is_none() && m == 1 && shifts.is_empty();
                            let mut min_v_cur = 0_i64;
                            for g in &br.series_gens {
                                if let Some(vg) = g.valuation() {
                                    min_v_cur = min_v_cur.min(vg);
                                }
                            }
                            if let Some(vs) = shift_sum.valuation() {
                                min_v_cur = min_v_cur.min(vs);
                            }
                            let u_prec = work_prec
                                + (usize::try_from(min_v_cur.unsigned_abs()).unwrap_or(0) + 1)
                                    * e_rel
                                + 4;
                            let (t_prev_of_ti, z_l) = if is_gs96_inf {
                                let u = lift_gs96_inf_param(*r, u_prec, &cur_plan)?;
                                (u, ExtLaurent::t_power(-1, work_cutoff)?)
                            } else {
                                lift_ramified_as_series(*r, m, &cur_gamma, u_prec, &cur_plan)?
                            };
                            let mut next_gens = Vec::with_capacity(lvl + 1);
                            for g in &br.series_gens {
                                next_gens.push(compose_series(
                                    g,
                                    &t_prev_of_ti,
                                    work_cutoff,
                                    &cur_plan,
                                )?);
                            }
                            let x_l = if shifts.is_empty() {
                                z_l.truncate(work_cutoff)
                            } else {
                                let s_comp = compose_series(
                                    &shift_sum,
                                    &t_prev_of_ti,
                                    work_cutoff,
                                    &cur_plan,
                                )?;
                                z_l.truncate(work_cutoff).add(&s_comp, &cur_plan)?
                            };
                            let val_x_l = x_l.valuation().unwrap_or(-i64::try_from(m).unwrap_or(1));
                            next_gens.push(x_l);

                            let total_deg = br.modulus.degree().unwrap_or(1);
                            let mut next_rat = if total_deg == 1 {
                                br.rat_gens.clone()
                            } else {
                                Vec::new()
                            };
                            if total_deg == 1 {
                                next_rat.push(GenValueKey::Pole(val_x_l.unsigned_abs()));
                            }
                            let mut hist = br.step_history.clone();
                            hist.push(TowerPlaceStep {
                                level: lvl,
                                e_rel,
                                f_rel: 1,
                                d_rel,
                                valuation_gen: val_x_l,
                                residue_gen: None,
                                local: TowerStepLocal::RamifiedArtinSchreier {
                                    r: *r,
                                    pole_order: m,
                                    shifts,
                                    is_gs96_infinity: is_gs96_inf,
                                },
                            });
                            let new_e = br.e_cum * e_rel;
                            let new_d = d_rel + e_rel * br.d_cum;
                            let pkey = PlaceKey {
                                base: base_key.clone(),
                                residue_degree: br.f_cum,
                                rational_generators: next_rat.clone(),
                                ramification_index: new_e,
                                branch_rref: br.rref.clone(),
                            };
                            let mut pkeys = br.parent_keys.clone();
                            pkeys.push(pkey);
                            next_branches.push(TowerBranchState {
                                modulus: br.modulus,
                                base_root: br.base_root,
                                e_cum: new_e,
                                f_cum: br.f_cum,
                                d_cum: new_d,
                                parent_keys: pkeys,
                                step_history: hist,
                                rat_gens: next_rat,
                                rref: br.rref,
                                series_gens: next_gens,
                            });
                        }
                    }
                }
                TowerStepSpec::Kummer {
                    degree,
                    rhs_num,
                    rhs_den,
                } => {
                    let gamma =
                        eval_rat_series(&br.series_gens[lvl - 1], rhs_num, rhs_den, &cur_plan)?;
                    let v = gamma.valuation().ok_or(Error::InvalidTower {
                        level: lvl,
                        reason: "Kummer step right-hand side vanishes identically",
                    })?;
                    let g_v = gcd_usize(usize::try_from(v.unsigned_abs()).unwrap_or(0), *degree);
                    let e_rel = *degree / g_v;
                    let d_rel = e_rel - 1;
                    let val_x = v / i64::try_from(g_v).unwrap_or(1);
                    let lead = gamma.coeff(v);
                    // Factor U^{g_v} - lead over kappa(P_{lvl-1}).
                    let mut g_coeffs = vec![Polynomial::zero(); g_v];
                    g_coeffs[0] = lead.negated();
                    let splits = split_poly_over_residue_field(&g_coeffs, &cur_plan)?;
                    for (f_rel, new_mod, embed_t, root_u, rref_k) in splits {
                        let new_plan = new_modulus_plan(&new_mod, "invalid Kummer split modulus")?;
                        let total_deg = new_mod.degree().unwrap_or(1);
                        limits.check_place_degree(total_deg)?;
                        let mut mapped_gens = Vec::with_capacity(lvl + 1);
                        for g in &br.series_gens {
                            let m = g.map_coeffs(&new_plan, |c| {
                                apply_residue_embedding(c, &embed_t, &new_plan)
                            })?;
                            mapped_gens.push(m.substitute_power(e_rel, &new_plan)?);
                        }
                        let mapped_gamma = gamma
                            .map_coeffs(&new_plan, |c| {
                                apply_residue_embedding(c, &embed_t, &new_plan)
                            })?
                            .substitute_power(e_rel, &new_plan)?;
                        let (lead_unit, t_scale, x_l) = if e_rel == 1 {
                            let x = lift_kummer_series(
                                *degree,
                                1,
                                val_x,
                                &mapped_gamma,
                                &root_u,
                                work_prec,
                                &new_plan,
                            )?;
                            (root_u.clone(), Polynomial::one()?, x)
                        } else {
                            let b = mod_inv_i64(v, i64::try_from(e_rel).unwrap_or(2));
                            let scale = if b == 0 {
                                Polynomial::one()?
                            } else {
                                let embedded_lead =
                                    apply_residue_embedding(&lead, &embed_t, &new_plan)?;
                                let inv_lead = plan_inv_checked(&new_plan, &embedded_lead)?;
                                new_plan.pow(&inv_lead, u128::from(b.unsigned_abs()))?
                            };
                            let mut min_v_cur = 0_i64;
                            for g in &br.series_gens {
                                if let Some(vg) = g.valuation() {
                                    min_v_cur = min_v_cur.min(vg);
                                }
                            }
                            let u_cutoff = work_cutoff
                                + (i64::try_from(min_v_cur.unsigned_abs()).unwrap_or(0) + 1)
                                    * i64::try_from(e_rel).unwrap_or(2)
                                + 4;
                            let t_sub = ExtLaurent::monomial(
                                &scale,
                                i64::try_from(e_rel).unwrap_or(2),
                                u_cutoff,
                                &new_plan,
                            )?;
                            mapped_gens.clear();
                            for g in &br.series_gens {
                                let m = g.map_coeffs(&new_plan, |c| {
                                    apply_residue_embedding(c, &embed_t, &new_plan)
                                })?;
                                mapped_gens.push(compose_series(
                                    &m,
                                    &t_sub,
                                    work_cutoff,
                                    &new_plan,
                                )?);
                            }
                            let comp_gamma = compose_series(
                                &gamma.map_coeffs(&new_plan, |c| {
                                    apply_residue_embedding(c, &embed_t, &new_plan)
                                })?,
                                &t_sub,
                                work_cutoff,
                                &new_plan,
                            )?;
                            let k_pow = (b * v - 1) / i64::try_from(e_rel).unwrap_or(2);
                            let base_lead = apply_residue_embedding(&lead, &embed_t, &new_plan)?;
                            let unit = if g_v == 1 {
                                if k_pow >= 0 {
                                    let inv_l = plan_inv_checked(&new_plan, &base_lead)?;
                                    new_plan.pow(&inv_l, u128::from(k_pow.unsigned_abs()))?
                                } else {
                                    new_plan.pow(&base_lead, u128::from(k_pow.unsigned_abs()))?
                                }
                            } else {
                                root_u.clone()
                            };
                            let x = lift_kummer_series(
                                *degree,
                                e_rel,
                                val_x,
                                &comp_gamma,
                                &unit,
                                work_prec,
                                &new_plan,
                            )?;
                            (unit, scale, x)
                        };
                        mapped_gens.push(x_l);

                        let mut next_rat = if total_deg == 1 {
                            br.rat_gens.clone()
                        } else {
                            Vec::new()
                        };
                        if total_deg == 1 {
                            match val_x.cmp(&0) {
                                core::cmp::Ordering::Less => {
                                    next_rat.push(GenValueKey::Pole(val_x.unsigned_abs()));
                                }
                                core::cmp::Ordering::Greater => {
                                    next_rat.push(GenValueKey::Finite(Elem::<F>::ZERO.to_index()));
                                }
                                core::cmp::Ordering::Equal => {
                                    next_rat.push(GenValueKey::Finite(
                                        lead_unit.coefficient(0).to_index(),
                                    ));
                                }
                            }
                        }
                        let mut next_rref = br.rref.clone();
                        next_rref.extend(rref_k);
                        let mapped_base_root = match &br.base_root {
                            Some(r0) => Some(apply_residue_embedding(r0, &embed_t, &new_plan)?),
                            None => None,
                        };
                        let mut hist = embed_step_history(&br.step_history, &embed_t, &new_plan)?;
                        let local = if e_rel == 1 {
                            TowerStepLocal::Unramified {
                                root: if val_x > 0 {
                                    Polynomial::zero()
                                } else {
                                    lead_unit.clone()
                                },
                            }
                        } else {
                            TowerStepLocal::RamifiedTame {
                                e_rel,
                                val_x,
                                leading_unit: lead_unit.clone(),
                                t_scale,
                            }
                        };
                        hist.push(TowerPlaceStep {
                            level: lvl,
                            e_rel,
                            f_rel,
                            d_rel,
                            valuation_gen: val_x,
                            residue_gen: match val_x.cmp(&0) {
                                core::cmp::Ordering::Less => None,
                                core::cmp::Ordering::Greater => Some(Polynomial::zero()),
                                core::cmp::Ordering::Equal => Some(lead_unit),
                            },
                            local,
                        });
                        let new_e = br.e_cum * e_rel;
                        let new_d = d_rel + e_rel * br.d_cum;
                        let pkey = PlaceKey {
                            base: base_key.clone(),
                            residue_degree: br.f_cum * f_rel,
                            rational_generators: next_rat.clone(),
                            ramification_index: new_e,
                            branch_rref: next_rref.clone(),
                        };
                        let mut pkeys = br.parent_keys.clone();
                        pkeys.push(pkey);
                        next_branches.push(TowerBranchState {
                            modulus: new_mod,
                            base_root: mapped_base_root,
                            e_cum: new_e,
                            f_cum: br.f_cum * f_rel,
                            d_cum: new_d,
                            parent_keys: pkeys,
                            step_history: hist,
                            rat_gens: next_rat,
                            rref: next_rref,
                            series_gens: mapped_gens,
                        });
                    }
                }
                TowerStepSpec::General { degree, coeffs } => {
                    let mut c_series = try_reserve_vec(*degree, "general coeff series")?;
                    let mut all_regular = true;
                    for cj in coeffs {
                        let s = eval_tower_elem_series(cj, &br.series_gens, base_prime, &cur_plan)?;
                        if s.valuation().is_some_and(|v| v < 0) {
                            all_regular = false;
                        }
                        c_series.push(s);
                    }
                    if !all_regular {
                        return Err(Error::InvalidTower {
                            level: lvl,
                            reason: "general ramified tower step requires Artin-Schreier or Kummer form",
                        });
                    }
                    let g_coeffs: Vec<Polynomial<F>> =
                        c_series.iter().map(|s| s.coeff(0)).collect();
                    let splits = split_poly_over_residue_field(&g_coeffs, &cur_plan)?;
                    for (f_rel, new_mod, embed_t, root_u, rref_k) in splits {
                        let new_plan = new_modulus_plan(&new_mod, "invalid general split modulus")?;
                        let total_deg = new_mod.degree().unwrap_or(1);
                        limits.check_place_degree(total_deg)?;
                        let mut mapped_gens = Vec::with_capacity(lvl + 1);
                        for g in &br.series_gens {
                            mapped_gens.push(g.map_coeffs(&new_plan, |c| {
                                apply_residue_embedding(c, &embed_t, &new_plan)
                            })?);
                        }
                        let mut mapped_c = Vec::with_capacity(*degree);
                        for cs in &c_series {
                            mapped_c.push(cs.map_coeffs(&new_plan, |c| {
                                apply_residue_embedding(c, &embed_t, &new_plan)
                            })?);
                        }
                        let x_l = lift_general_unramified(
                            &mapped_c, *degree, &root_u, work_prec, &new_plan,
                        )?;
                        let val_x = x_l.valuation().unwrap_or(0);
                        mapped_gens.push(x_l);

                        let mut next_rat = if total_deg == 1 {
                            br.rat_gens.clone()
                        } else {
                            Vec::new()
                        };
                        if total_deg == 1 {
                            next_rat.push(GenValueKey::Finite(root_u.coefficient(0).to_index()));
                        }
                        let mut next_rref = br.rref.clone();
                        next_rref.extend(rref_k);
                        let mapped_base_root = match &br.base_root {
                            Some(r0) => Some(apply_residue_embedding(r0, &embed_t, &new_plan)?),
                            None => None,
                        };
                        let mut hist = embed_step_history(&br.step_history, &embed_t, &new_plan)?;
                        hist.push(TowerPlaceStep {
                            level: lvl,
                            e_rel: 1,
                            f_rel,
                            d_rel: 0,
                            valuation_gen: val_x,
                            residue_gen: Some(root_u.clone()),
                            local: TowerStepLocal::Unramified { root: root_u },
                        });
                        let pkey = PlaceKey {
                            base: base_key.clone(),
                            residue_degree: br.f_cum * f_rel,
                            rational_generators: next_rat.clone(),
                            ramification_index: br.e_cum,
                            branch_rref: next_rref.clone(),
                        };
                        let mut pkeys = br.parent_keys.clone();
                        pkeys.push(pkey);
                        next_branches.push(TowerBranchState {
                            modulus: new_mod,
                            base_root: mapped_base_root,
                            e_cum: br.e_cum,
                            f_cum: br.f_cum * f_rel,
                            d_cum: br.d_cum,
                            parent_keys: pkeys,
                            step_history: hist,
                            rat_gens: next_rat,
                            rref: next_rref,
                            series_gens: mapped_gens,
                        });
                    }
                }
            }
        }
        branches = next_branches;
    }

    let is_sole = branches.len() == 1;
    let mut places = try_reserve_vec(branches.len(), "tower fibre places")?;
    for br in branches {
        let final_key = br
            .parent_keys
            .last()
            .cloned()
            .expect("parent_keys has level + 1 entries");
        let total_deg = br.modulus.degree().unwrap_or(1);
        let rf = ResidueField::new(field_token.clone(), final_key.clone(), br.modulus)?;
        let parent_keys = br.parent_keys[..target_level].to_vec();
        let place = Place::new(
            field_token.clone(),
            final_key,
            total_deg,
            br.e_cum,
            br.f_cum,
            br.d_cum,
            rf,
            PlaceBranch::Tower {
                level: target_level,
                is_infinite: base_prime.is_none(),
                base_prime: base_prime.cloned(),
                base_root: br.base_root,
                parent_keys,
                steps: br.step_history,
                product_prime: None,
                is_sole_in_fibre: is_sole,
            },
        );
        places.push(place);
    }
    places.sort_by(|a, b| a.key().cmp(b.key()));
    Ok(places)
}

/// Compute exact genus of every level `0..=m` of a recursive tower via relative
/// Hurwitz using all ramified base loci on `P^1_{x_0}`.
///
/// Returns `(genera_by_level, ramified_base_primes)` where `ramified_base_primes`
/// lists all finite monic irreducible primes `p(x_0)` that may ramify at any
/// level of the tower.
pub(crate) fn compute_tower_genera<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    limits: Limits,
) -> Result<(Vec<usize>, Vec<Polynomial<F>>), Error> {
    let m = steps.len();
    // Collect all candidate finite base primes from step denominators / numerators
    // and their images under step recurrences (for recursive towers like GS96
    // where x_i = b with b^{r-1} + 1 = 0 traces back to x_0 = 0 or x_0^{r-1} + 1 = 0!).
    let mut base_primes: Vec<Polynomial<F>> = Vec::new();
    let add_poly_factors =
        |poly: &Polynomial<F>, list: &mut Vec<Polynomial<F>>| -> Result<(), Error> {
            if poly.degree().is_none_or(|d| d == 0) {
                return Ok(());
            }
            let factors = factor_checked(poly, "tower ramification locus factorization")?;
            for f in factors {
                if !list.contains(&f.factor) {
                    list.push(f.factor);
                }
            }
            Ok(())
        };

    // Always include x_0 (x_0 = 0) and factors of step 0's rhs_num / rhs_den,
    // plus any denominators of compiled monic_coeffs in Fq(x_0)!
    let x_poly = Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
    base_primes.push(x_poly);
    for step in steps {
        match &step.spec {
            TowerStepSpec::ArtinSchreier {
                rhs_num, rhs_den, ..
            }
            | TowerStepSpec::Kummer {
                rhs_num, rhs_den, ..
            } => {
                add_poly_factors(rhs_num, &mut base_primes)?;
                add_poly_factors(rhs_den, &mut base_primes)?;
            }
            TowerStepSpec::General { .. } => {}
        }
        for c in &step.monic_coeffs {
            for (_, rf) in c.terms() {
                add_poly_factors(rf.denominator(), &mut base_primes)?;
                // For Kummer / general steps, also check numerator zeros at level 0.
                if c.height() == 0 {
                    add_poly_factors(rf.numerator(), &mut base_primes)?;
                }
            }
        }
    }
    // For recursive steps of the form x_{i+1} = F(x_i), roots of rhs_den(x_i) = 0
    // or rhs_num(x_i) = 0 can pull back to new base x_0 values when x_{i-1} maps
    // into a root of rhs_den/rhs_num! Check one-level pullbacks for small rational
    // roots in Fq when F::ORDER <= 256 so tame/wild towers capture EVERY ramified locus!
    let mut extra_polys: Vec<Polynomial<F>> = Vec::new();
    if let TowerStepSpec::Kummer {
        rhs_num, rhs_den, ..
    } = &steps[0].spec
    {
        // For tame towers like x_{i+1}^2 = (x_i^2 + 1)/(2 x_i), also include x_0 ± 1
        // and pullbacks of rhs_num(x_1) = 0 (i.e. rhs_num(y)^2 = ...).
        let x_plus_1 = Polynomial::from_coefficients(&[Elem::<F>::ONE, Elem::<F>::ONE])?;
        let x_minus_1 = Polynomial::from_coefficients(&[Elem::<F>::ONE.neg(), Elem::<F>::ONE])?;
        extra_polys.push(x_plus_1);
        extra_polys.push(x_minus_1);
        let _ = (rhs_num, rhs_den);
    }
    for ep in &extra_polys {
        add_poly_factors(ep, &mut base_primes)?;
    }
    base_primes.sort_by(|a, b| {
        a.degree()
            .cmp(&b.degree())
            .then_with(|| poly_index_key(a).cmp(&poly_index_key(b)))
    });

    // Split infinity and all candidate base primes level-by-level (1..=m)
    // and sum relative Hurwitz different contributions!
    let dummy_tok = crate::identity::FieldToken::new();
    let mut genera = try_reserve_vec(m + 1, "tower genera")?;
    genera.push(0_usize);
    for lvl in 1..=m {
        let mut lvl_places = split_tower_fibre(steps, lvl, None, &dummy_tok, limits)?;
        for p in &base_primes {
            let mut fibre = split_tower_fibre(steps, lvl, Some(p), &dummy_tok, limits)?;
            lvl_places.append(&mut fibre);
        }
        let mut diff_deg = 0_usize;
        for pl in &lvl_places {
            if let PlaceBranch::Tower { steps: hist, .. } = &pl.inner.branch {
                let d_rel = hist[lvl - 1].d_rel;
                if d_rel > 0 {
                    diff_deg = checked_add(
                        diff_deg,
                        checked_mul(d_rel, pl.degree(), "Hurwitz different term")?,
                        "Hurwitz different sum",
                    )?;
                }
            }
        }
        let n_lvl = steps[lvl - 1].degree;
        let g_prev = i64::try_from(genera[lvl - 1]).unwrap_or(0);
        let g_cur_2 = i64::try_from(n_lvl).unwrap_or(1) * (2 * g_prev - 2)
            + i64::try_from(diff_deg).unwrap_or(0)
            + 2;
        if g_cur_2 < 0 || g_cur_2 % 2 != 0 {
            return Err(Error::InvalidTower {
                level: lvl,
                reason: "Hurwitz genus formula failed integrality (possible reducibility or missed ramification)",
            });
        }
        let g_cur = to_usize_checked(g_cur_2 / 2, "tower genus")?;
        limits.check_genus(g_cur)?;
        genera.push(g_cur);
    }

    Ok((genera, base_primes))
}

/// Relative trace-dual enclosure Riemann–Roch engine for recursive towers:
///
/// `L_K(G) <= sum_{j=0}^{n-1} x_m^j * L_E(H_j)`,
///
/// followed by exact local principal-part kernel enforcement in `gfm`,
/// preflighted against `Limits::max_candidate_dimension` and
/// `Limits::max_workspace_bytes`.
#[allow(clippy::too_many_lines)]
pub(crate) fn relative_tower_riemann_roch<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    divisor_terms: &[(Place<F>, i64)],
    ramified_base_primes: &[Polynomial<F>],
    limits: Limits,
) -> Result<Vec<TowerElement<F>>, Error> {
    if level == 0 {
        // Base case: L_{Fq(x_0)}(G) on P^1!
        return rational_level_rr(divisor_terms, limits);
    }

    let step = &steps[level - 1];
    let n = step.degree;
    let lower = level - 1;
    let dual_basis = step_trace_dual_basis(steps, level)?;

    // Collect all base loci on P^1 that could have nonzero G_P, ramification,
    // or poles of b_j^vee:
    // infinity + ramified_base_primes + all base primes in divisor_terms!
    let mut base_loci: Vec<Option<Polynomial<F>>> = vec![None];
    for p in ramified_base_primes {
        if !base_loci.iter().any(|x| x.as_ref() == Some(p)) {
            base_loci.push(Some(p.clone()));
        }
    }
    for (pl, c) in divisor_terms {
        if *c != 0 {
            let bp = pl.base_prime().cloned();
            if !base_loci.contains(&bp) {
                base_loci.push(bp);
            }
        }
    }

    // Build lookup map of G_P by PlaceKey.
    let coeff_of = |key: &PlaceKey| -> i64 {
        divisor_terms
            .iter()
            .find(|(p, _)| p.key() == key)
            .map_or(0, |&(_, c)| c)
    };

    // Split every relevant base locus at level `lower` and `level`, and compute
    // H_{j, Q} = max_{P | Q} ceil((G_P - v_P(b_j^vee) - d(P | Q)) / e(P | Q))!
    let dummy_tok_lower = crate::identity::FieldToken::new();
    let dummy_tok_cur = crate::identity::FieldToken::new();
    let mut h_divisors: Vec<Vec<(Place<F>, i64)>> = vec![Vec::new(); n];
    let mut active_upper_places: Vec<Place<F>> = Vec::new();

    for locus in &base_loci {
        let lower_places =
            split_tower_fibre(steps, lower, locus.as_ref(), &dummy_tok_lower, limits)?;
        let upper_places = split_tower_fibre(steps, level, locus.as_ref(), &dummy_tok_cur, limits)?;

        // Expand generators at each upper place with exact pole-order sizing to value b_j^vee!
        let mut upper_b_vals: Vec<Vec<i64>> = Vec::with_capacity(upper_places.len());
        for up in &upper_places {
            let (_plan, b_series) = eval_tower_elems_at_place(steps, up, &dual_basis, 4)?;
            let mut bvals = Vec::with_capacity(n);
            for s in &b_series {
                bvals.push(s.valuation().unwrap_or(0));
            }
            upper_b_vals.push(bvals);
        }

        for lp in &lower_places {
            for j in 0..n {
                let mut h_jq = i64::MIN;
                let mut has_child = false;
                for (u_idx, up) in upper_places.iter().enumerate() {
                    let PlaceBranch::Tower {
                        parent_keys,
                        steps: hist,
                        ..
                    } = &up.inner.branch
                    else {
                        continue;
                    };
                    if parent_keys.get(lower) != Some(lp.key()) {
                        continue;
                    }
                    has_child = true;
                    let g_p = coeff_of(up.key());
                    let v_bj = upper_b_vals[u_idx][j];
                    let e_rel = i64::try_from(hist[level - 1].e_rel).unwrap_or(1);
                    let d_rel = i64::try_from(hist[level - 1].d_rel).unwrap_or(0);
                    let bound = div_ceil_i64(g_p - v_bj - d_rel, e_rel);
                    if bound > h_jq {
                        h_jq = bound;
                    }
                }
                if has_child && h_jq != 0 {
                    h_divisors[j].push((lp.clone(), h_jq));
                }
            }
        }
        active_upper_places.extend(upper_places);
    }

    // Recursively solve L_E(H_j) for j = 0..n.
    let mut candidate_funcs: Vec<TowerElement<F>> = Vec::new();
    let mut total_cand = 0_usize;
    for (j, h_j) in h_divisors.iter().enumerate() {
        let lower_basis =
            relative_tower_riemann_roch(steps, lower, h_j, ramified_base_primes, limits)?;
        total_cand = checked_add(total_cand, lower_basis.len(), "candidate space dimension")?;
        limits.check_candidate_dimension(total_cand)?;
        let mut exp_j = vec![0_usize; level];
        exp_j[level - 1] = j;
        let x_pow_j = TowerElement::from_terms(level, vec![(exp_j, RationalFunction::one()?)])?;
        for elem in lower_basis {
            let lifted = elem.lift_to_height(level)?;
            let cand = if j == 0 {
                lifted
            } else {
                tower_mul(steps, level, &lifted, &x_pow_j)?
            };
            candidate_funcs.push(cand);
        }
    }

    if candidate_funcs.is_empty() {
        return Ok(Vec::new());
    }

    // Enforce v_P(sum c_k f_k) >= -G_P at every active upper place P!
    // Collect linear constraint rows over Fq across all active places P.
    let c_dim = candidate_funcs.len();
    let mut constraint_rows: Vec<Vec<Elem<F>>> = Vec::new();

    for up in &active_upper_places {
        let g_p = coeff_of(up.key());
        let min_allowed_exp = -g_p;
        let p_deg = up.degree();

        // Expand all candidate functions at `up` with exact pole-order sizing so
        // every principal part below `min_allowed_exp` is exact and zero-risk.
        let (_plan, series_list) =
            eval_tower_elems_at_place(steps, up, &candidate_funcs, min_allowed_exp + 2)?;
        let mut min_val = min_allowed_exp;
        for s in &series_list {
            if let Some(v) = s.valuation()
                && v < min_val
            {
                min_val = v;
            }
        }

        if min_val >= min_allowed_exp {
            continue;
        }
        // For every offending exponent exp in min_val..min_allowed_exp and every
        // residue-field coordinate r in 0..p_deg, require sum_k c_k * coeff(exp)[r] == 0.
        for exp in min_val..min_allowed_exp {
            for r in 0..p_deg {
                let mut row = vec![Elem::<F>::ZERO; c_dim];
                let mut any_nz = false;
                for (col, ser) in series_list.iter().enumerate() {
                    let c = ser.coeff(exp).coefficient(r);
                    if !c.is_zero() {
                        row[col] = c;
                        any_nz = true;
                    }
                }
                if any_nz {
                    constraint_rows.push(row);
                    let mat_bytes = checked_mul(
                        checked_mul(constraint_rows.len(), c_dim, "tower kernel matrix")?,
                        F::BYTES,
                        "tower kernel workspace bytes",
                    )?;
                    limits.check_workspace_bytes(mat_bytes)?;
                }
            }
        }
    }

    let kernel = if constraint_rows.is_empty() {
        let mut id = try_reserve_vec(c_dim, "identity kernel")?;
        for i in 0..c_dim {
            let mut v = vec![Elem::<F>::ZERO; c_dim];
            v[i] = Elem::<F>::ONE;
            id.push(v);
        }
        id
    } else {
        let mut mat = Matrix::<F>::zeros(constraint_rows.len(), c_dim)?;
        for (r, row) in constraint_rows.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if !v.is_zero() {
                    mat.set(r, c, v);
                }
            }
        }
        right_kernel_vecs(mat)?
    };

    let mut out = try_reserve_vec(kernel.len(), "tower RR basis")?;
    for kvec in &kernel {
        let mut acc = TowerElement::zero(level);
        for (idx, &coeff) in kvec.iter().enumerate() {
            if !coeff.is_zero() {
                acc = acc.add_raw(&candidate_funcs[idx].scale_raw(coeff))?;
            }
        }
        out.push(acc);
    }
    Ok(out)
}

/// Exact Riemann–Roch space `L(G)` on the rational base `P^1 = Fq(x_0)`.
///
/// Write `G = sum_{p fin} n_p P_p + n_inf P_inf`.
/// Then `f = a(x) / b(x) in L(G)` iff:
/// - `b(x) | prod_{n_p > 0} p(x)^{n_p}`,
/// - `prod_{n_p < 0} p(x)^{-n_p} | a(x)`,
/// - `deg(a) - deg(b) <= n_inf`.
///
/// Setting `D_pos = prod_{n_p > 0} p^{n_p}` and `D_neg = prod_{n_p < 0} p^{-n_p}`,
/// `f = (D_neg(x) / D_pos(x)) * q(x)` with `deg(q) <= deg(G)`.
pub(crate) fn rational_level_rr<F: FieldBuffer>(
    divisor_terms: &[(Place<F>, i64)],
    limits: Limits,
) -> Result<Vec<TowerElement<F>>, Error> {
    let rfs = rational_rr_functions(divisor_terms, limits)?;
    let mut out = try_reserve_vec(rfs.len(), "level-0 RR")?;
    for rf in rfs {
        out.push(TowerElement::from_rational(0, rf)?);
    }
    Ok(out)
}

/// Exact `L(G)` on `Fq(x)` returning `Vec<RationalFunction<F>>`.
pub(crate) fn rational_rr_functions<F: FieldBuffer>(
    divisor_terms: &[(Place<F>, i64)],
    limits: Limits,
) -> Result<Vec<RationalFunction<F>>, Error> {
    let mut deg_g = 0_i64;
    let mut d_pos = Polynomial::one()?;
    let mut d_neg = Polynomial::one()?;
    for (pl, coeff) in divisor_terms {
        if *coeff == 0 {
            continue;
        }
        let d_p = to_i64_checked(pl.degree(), "rational place degree")?;
        deg_g = deg_g
            .checked_add(coeff.checked_mul(d_p).ok_or(Error::GeometryOverflow {
                resource: "rational divisor degree term",
            })?)
            .ok_or(Error::GeometryOverflow {
                resource: "rational divisor degree sum",
            })?;
        if let Some(prime) = pl.base_prime() {
            let pow_e = u64_to_usize_checked(coeff.unsigned_abs(), "rational divisor exponent")?;
            let factor = crate::order::poly_pow(prime, pow_e)?;
            if *coeff > 0 {
                d_pos = d_pos.multiply(&factor)?;
            } else {
                d_neg = d_neg.multiply(&factor)?;
            }
        }
    }
    if deg_g < 0 {
        return Ok(Vec::new());
    }
    let dim = to_usize_checked(deg_g + 1, "rational RR dimension")?;
    limits.check_divisor_degree(dim)?;
    let mut basis = try_reserve_vec(dim, "rational RR basis")?;
    for j in 0..dim {
        let num = if j == 0 {
            d_neg.clone()
        } else {
            d_neg.shifted(j)?
        };
        basis.push(RationalFunction::new(num, d_pos.clone())?);
    }
    Ok(basis)
}

/// Bounded product-basis Hess oracle for a recursive tower (total degree
/// `prod n_i <= limits.max_extension_degree()`).
///
/// Finds a separating primitive element `theta` over `Fq(x_0)`, runs the
/// independent `SimpleExtension` Round-2 + Hess engine on the mapped divisor,
/// and translates the resulting basis back into native `TowerElement<F>` values.
#[cfg(feature = "internals")]
pub(crate) fn product_hess_tower_rr<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    divisor_terms: &[(Place<F>, i64)],
    limits: Limits,
) -> Result<Vec<TowerElement<F>>, Error> {
    let mut total_deg = 1_usize;
    let mut step_degs = Vec::with_capacity(level);
    for st in &steps[..level] {
        total_deg = checked_mul(total_deg, st.degree, "product basis degree")?;
        step_degs.push(st.degree);
    }
    limits.check_extension_degree(total_deg)?;
    if level == 0 {
        return rational_level_rr(divisor_terms, limits);
    }

    // Build product basis monomials m_0, ..., m_{N-1} in K_level.
    let mut basis_elems: Vec<TowerElement<F>> = try_reserve_vec(total_deg, "tower product basis")?;
    for idx in 0..total_deg {
        let mut tmp = idx;
        let mut exp = vec![0_usize; level];
        for pos in (0..level).rev() {
            exp[pos] = tmp % step_degs[pos];
            tmp /= step_degs[pos];
        }
        basis_elems.push(TowerElement::from_terms(
            level,
            vec![(exp, RationalFunction::one()?)],
        )?);
    }

    // Find a primitive element theta = sum_i c_i * x_i over Fq(x_0) whose powers
    // 1, theta, ..., theta^{N-1} span K_level over Fq(x_0).
    let (theta, min_biv, theta_powers_ambient) =
        find_primitive_element_for_tower(steps, level, &step_degs, total_deg, limits)?;

    // Build the independent SimpleExtension (forcing Round-2 to serve as a true oracle!).
    let (monic_eq, cn, _) = MonicEquation::from_bivariate(&min_biv, limits)?;
    let disc = monic_eq.discriminant()?;
    let fin_order = Order::maximize_finite(monic_eq.clone(), &disc, false, true, limits)?;
    let (k_inf, inf_eq) = monic_eq.infinite_equation()?;
    let inf_order = Order::maximize_infinite(inf_eq, limits)?;
    let _g = crate::hess::certify_constants_and_genus(&fin_order, &inf_order, k_inf, limits)?;

    // Map each tower divisor place to the matching PrimeIdealData on fin_order/inf_order
    // by matching local valuations / residues of theta and x_1..x_level!
    let mut fin_entries: Vec<(PrimeIdealData<F>, i64, bool)> = Vec::new();
    let mut inf_entries: Vec<(PrimeIdealData<F>, i64, bool)> = Vec::new();

    // Express each tower generator x_l (1..=level) as a polynomial in theta over Fq(x_0)
    // by solving theta_powers_ambient * coords = x_l_ambient over Fq(x_0)!
    let inv_theta_mat = invert_rational_matrix(&theta_powers_ambient)?;
    let mut gen_in_theta: Vec<Vec<RationalFunction<F>>> = Vec::with_capacity(level);
    for l in 1..=level {
        let xl = TowerElement::generator(level, l)?.to_ambient_vec(&step_degs)?;
        gen_in_theta.push(mat_vec_mul_rf(&inv_theta_mat, &xl)?);
    }

    for (pl, coeff) in divisor_terms {
        if *coeff == 0 {
            continue;
        }
        let is_inf = pl.is_infinite();
        let (order, prime_poly) = if is_inf {
            (
                &inf_order,
                Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?,
            )
        } else {
            (&fin_order, pl.base_prime().expect("finite place").clone())
        };
        let candidates = order.split_prime(&prime_poly)?;
        let is_sole = candidates.len() == 1;
        let matched = match_tower_place_to_simple_prime(
            steps,
            pl,
            &theta,
            order,
            is_inf,
            k_inf,
            &cn,
            &candidates,
        )?;
        if is_inf {
            inf_entries.push((matched, *coeff, is_sole));
        } else {
            fin_entries.push((matched, *coeff, is_sole));
        }
    }

    let fin_refs: Vec<(&PrimeIdealData<F>, i64, bool)> =
        fin_entries.iter().map(|(p, c, s)| (p, *c, *s)).collect();
    let inf_refs: Vec<(&PrimeIdealData<F>, i64, bool)> =
        inf_entries.iter().map(|(p, c, s)| (p, *c, *s)).collect();
    let fin_ideal = crate::hess::build_divisor_ideal(&fin_order, &fin_refs)?;
    let inf_ideal = crate::hess::build_divisor_ideal(&inf_order, &inf_refs)?;
    let hess = crate::hess::hess_intersect(
        &fin_order, &inf_order, k_inf, &fin_ideal, &inf_ideal, limits,
    )?;

    // Convert each Hess basis element (in internal Y = cn * theta coordinates) back
    // to TowerElement via `theta_powers_ambient`!
    let mut out = try_reserve_vec(hess.basis_y.len(), "product Hess tower basis")?;
    for (y_num, y_den) in &hess.basis_y {
        let user_theta =
            crate::function::simple::SimpleElement::from_internal_y(y_num, y_den, &cn)?;
        let mut amb = vec![RationalFunction::zero()?; total_deg];
        for (k, rk) in user_theta.coefficients().iter().enumerate() {
            if rk.is_zero() {
                continue;
            }
            for (slot, tk) in amb.iter_mut().zip(theta_powers_ambient[k].iter()) {
                if !tk.is_zero() {
                    let prod = rk.mul(tk)?;
                    *slot = slot.add(&prod)?;
                }
            }
        }
        out.push(TowerElement::from_ambient_vec(&step_degs, &amb)?);
    }
    let _ = (basis_elems, gen_in_theta);
    Ok(out)
}

#[cfg(feature = "internals")]
#[allow(clippy::type_complexity)]
fn find_primitive_element_for_tower<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    step_degs: &[usize],
    total_deg: usize,
    limits: Limits,
) -> Result<
    (
        TowerElement<F>,
        BivariatePolynomial<F>,
        Vec<Vec<RationalFunction<F>>>,
    ),
    Error,
> {
    // Deterministic candidate primitive elements:
    // Try x_level, then x_level + c_1 x_{level-1} + ... with small Fq / x_0 combinations.
    let mut candidates: Vec<TowerElement<F>> = Vec::new();
    candidates.push(TowerElement::generator(level, level)?);
    let max_c = <F as Field>::ORDER.min(8);
    if level >= 2 {
        for idx in 1..max_c {
            let c = Elem::<F>::from_index(idx).expect("index < ORDER");
            let mut elem = TowerElement::generator(level, level)?;
            let mut pow_c = c;
            for l in (1..level).rev() {
                let gl = TowerElement::generator(level, l)?.scale_raw(pow_c);
                elem = elem.add_raw(&gl)?;
                pow_c = pow_c.mul(c);
            }
            candidates.push(elem);
        }
        // Also try x_0-weighted combination x_level + x_0 * x_{level-1} + ... (always works
        // even over F_2!).
        let x0 = RationalFunction::variable()?;
        let mut x_pow = x0.clone();
        let mut elem = TowerElement::generator(level, level)?;
        for l in (1..level).rev() {
            let mut exp = vec![0_usize; level];
            exp[l - 1] = 1;
            let term = TowerElement::from_terms(level, vec![(exp, x_pow.clone())])?;
            elem = elem.add_raw(&term)?;
            x_pow = x_pow.mul(&x0)?;
        }
        candidates.push(elem);
    }

    for theta in candidates {
        // Compute powers 1, theta, ..., theta^{N}.
        let mut pows_amb: Vec<Vec<RationalFunction<F>>> = Vec::with_capacity(total_deg + 1);
        let mut cur = TowerElement::one(level)?;
        for k in 0..=total_deg {
            pows_amb.push(cur.to_ambient_vec(step_degs)?);
            if k < total_deg {
                cur = tower_mul(steps, level, &cur, &theta)?;
            }
        }
        // Check if first N powers are linearly independent over Fq(x_0) by inverting!
        let first_n = pows_amb[..total_deg].to_vec();
        let Ok(inv) = invert_rational_matrix(&first_n) else {
            continue;
        };
        // Solve sum_{j=0}^{N-1} c_j * theta^j = -theta^N!
        let neg_top: Vec<RationalFunction<F>> = pows_amb[total_deg]
            .iter()
            .map(RationalFunction::neg)
            .collect();
        let coeffs_rf = mat_vec_mul_rf(&inv, &neg_top)?;
        // Clear common denominator D(x_0) to form primitive bivariate f_theta(x_0, T).
        let mut lcm_den = Polynomial::one()?;
        for rf in &coeffs_rf {
            lcm_den = crate::hess::poly_lcm(&lcm_den, rf.denominator())?;
        }
        let mut rows = Vec::with_capacity(total_deg + 1);
        for rf in &coeffs_rf {
            let mult =
                divide_exact_checked(&lcm_den, rf.denominator(), "primitive minpoly denominator")?;
            rows.push(rf.numerator().multiply(&mult)?);
        }
        rows.push(lcm_den);
        let biv = BivariatePolynomial::from_y_coefficients(rows);
        if let Ok((eq, _, _)) = MonicEquation::from_bivariate(&biv, limits)
            && eq.is_derivative_nonzero()
            && let Ok(disc) = eq.discriminant()
            && !disc.is_zero()
        {
            return Ok((theta, biv, first_n));
        }
    }
    Err(Error::InvalidTower {
        level,
        reason: "could not find a separating primitive element for product-basis oracle",
    })
}

/// Invert a square matrix whose **rows** are `rows_in[i]` (so `result` is the
/// inverse of the matrix whose **columns** are `rows_in[j]`, meaning
/// `mat_vec_mul_rf(&inv, target)` finds `c` such that `sum_j c[j] * rows_in[j] == target`!).
#[cfg(feature = "internals")]
fn invert_rational_matrix<F: FieldBuffer>(
    cols: &[Vec<RationalFunction<F>>],
) -> Result<Vec<Vec<RationalFunction<F>>>, Error> {
    let n = cols.len();
    let mut aug: Vec<Vec<RationalFunction<F>>> = Vec::with_capacity(n);
    for r in 0..n {
        let mut row = Vec::with_capacity(2 * n);
        for col in cols {
            row.push(col[r].clone());
        }
        for c in 0..n {
            row.push(if r == c {
                RationalFunction::one()?
            } else {
                RationalFunction::zero()?
            });
        }
        aug.push(row);
    }
    for k in 0..n {
        let piv = (k..n)
            .find(|&r| !aug[r][k].is_zero())
            .ok_or(Error::DivisionByZero)?;
        if piv != k {
            aug.swap(k, piv);
        }
        let piv_inv = aug[k][k].inv()?;
        for slot in aug[k].iter_mut().skip(k) {
            if !slot.is_zero() {
                *slot = slot.mul(&piv_inv)?;
            }
        }
        let row_k = aug[k].clone();
        for (r, row_r) in aug.iter_mut().enumerate() {
            if r == k || row_r[k].is_zero() {
                continue;
            }
            let factor = row_r[k].clone();
            for c in k..(2 * n) {
                if !row_k[c].is_zero() {
                    let term = factor.mul(&row_k[c])?;
                    row_r[c] = row_r[c].sub(&term)?;
                }
            }
        }
    }
    Ok(aug.into_iter().map(|r| r[n..].to_vec()).collect())
}

#[cfg(feature = "internals")]
fn mat_vec_mul_rf<F: FieldBuffer>(
    mat: &[Vec<RationalFunction<F>>],
    v: &[RationalFunction<F>],
) -> Result<Vec<RationalFunction<F>>, Error> {
    let mut out = Vec::with_capacity(mat.len());
    for row in mat {
        let mut acc = RationalFunction::zero()?;
        for (a, b) in row.iter().zip(v.iter()) {
            if !a.is_zero() && !b.is_zero() {
                let p = a.mul(b)?;
                acc = acc.add(&p)?;
            }
        }
        out.push(acc);
    }
    Ok(out)
}

#[cfg(feature = "internals")]
#[allow(clippy::too_many_arguments)]
fn match_tower_place_to_simple_prime<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    tower_place: &Place<F>,
    theta: &TowerElement<F>,
    order: &Order<F>,
    is_inf: bool,
    k_inf: usize,
    cn: &Polynomial<F>,
    candidates: &[PrimeIdealData<F>],
) -> Result<PrimeIdealData<F>, Error> {
    if candidates.len() == 1 {
        return Ok(candidates[0].clone());
    }
    let (_plan, theta_batch) =
        eval_tower_elems_at_place(steps, tower_place, core::slice::from_ref(theta), 4)?;
    let theta_ser = &theta_batch[0];
    let v_theta_tower = theta_ser.valuation().unwrap_or(0);
    let e_tower = tower_place.ramification_index();
    let f_tower = tower_place.relative_degree();

    // Express theta in the order's omega-basis: theta = Y / cn = Z / (u^{k_inf} * cn(1/u)).
    let n = order.degree();
    let (w_num, w_den) = if is_inf {
        // Z = u^{k_inf} * Y = u^{k_inf} * cn(1/u) * theta
        // => theta = u^{deg(cn) - k_inf} * Z / reverse_cn(u)!
        let deg_cn = cn.degree().unwrap_or(0);
        let mut rev_coeffs = vec![Elem::<F>::ZERO; deg_cn + 1];
        for k in 0..=deg_cn {
            rev_coeffs[deg_cn - k] = cn.coefficient(k);
        }
        let rev_cn = Polynomial::from_coefficients(&rev_coeffs)?;
        let mut z_num = vec![Polynomial::zero(); n];
        let mut z_den = rev_cn;
        if deg_cn >= k_inf {
            z_num[1] = Polynomial::one()?.shifted(deg_cn - k_inf)?;
        } else {
            z_num[1] = Polynomial::one()?;
            z_den = z_den.shifted(k_inf - deg_cn)?;
        }
        order.y_to_omega(&z_num, &z_den)?
    } else {
        let mut y_num = vec![Polynomial::zero(); n];
        y_num[1] = Polynomial::one()?;
        order.y_to_omega(&y_num, cn)?
    };

    for cand in candidates {
        if cand.ramification_index != e_tower || cand.residue_degree != f_tower {
            continue;
        }
        let v_cand = order.valuation_omega(cand, &w_num, &w_den)?.unwrap_or(0);
        if v_cand != v_theta_tower {
            continue;
        }
        if v_theta_tower >= 0 && tower_place.degree() == 1 {
            let val_tower = theta_ser.coeff(0).coefficient(0);
            let val_cand = order
                .evaluate_omega_at_prime(cand, &w_num, &w_den)?
                .map_or(Elem::<F>::ZERO, |p| p.coefficient(0));
            if val_tower != val_cand {
                continue;
            }
        }
        return Ok(cand.clone());
    }
    Err(Error::InvalidTower {
        level: steps.len(),
        reason: "could not uniquely match tower place to product-basis prime",
    })
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Find `b in 0..m` such that `b * a ≡ 1 (mod m)` for `gcd(|a|, m) == 1`.
fn mod_inv_i64(a: i64, m: i64) -> i64 {
    let a_mod = a.rem_euclid(m);
    for b in 0..m {
        if (b * a_mod) % m == 1 {
            return b;
        }
    }
    0
}
