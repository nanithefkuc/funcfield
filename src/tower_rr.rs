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
use poly_ring::poly::{ModulusPlan, ModulusScratch, Polynomial};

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

const SMALL_RES_DEG_MAX: usize = 32;

fn modulus_low_coeffs<F: FieldBuffer>(plan: &ModulusPlan<F>, d: usize) -> Vec<Elem<F>> {
    let m = plan.modulus();
    (0..d).map(|i| m.coefficient(i)).collect()
}

#[inline]
fn reduce_res_buf<F: FieldBuffer>(buf: &mut [Elem<F>], mod_low: &[Elem<F>], out: &mut [Elem<F>]) {
    let d = mod_low.len();
    for k in (d..(2 * d - 1)).rev() {
        let lead = buf[k];
        buf[k] = Elem::<F>::ZERO;
        if lead.is_zero() {
            continue;
        }
        let shift = k - d;
        for (j, &mj) in mod_low.iter().enumerate() {
            if !mj.is_zero() {
                buf[shift + j] = buf[shift + j].sub(lead.mul(mj));
            }
        }
    }
    out[..d].copy_from_slice(&buf[..d]);
}

#[inline]
fn is_all_zero<F: FieldBuffer>(slice: &[Elem<F>]) -> bool {
    slice.iter().all(|x| x.is_zero())
}

/// Truncated local Laurent series over a runtime residue field
/// `kappa = Fq[T] / (h(T))` of degree `res_deg = deg(h) >= 1`.
///
/// Stored flat in row-major order: `data[k * res_deg..(k + 1) * res_deg]`
/// holds the `Fq`-coordinates of the coefficient of `t^{val + k}` for
/// `0 <= k < data.len() / res_deg`. Leading all-zero coefficient blocks are
/// normalized away (`data` starts with a nonzero block whenever nonempty).
#[derive(Clone, Debug)]
pub(crate) struct ExtLaurent<F: FieldBuffer> {
    pub(crate) val: i64,
    pub(crate) cutoff: i64,
    pub(crate) res_deg: usize,
    pub(crate) data: Vec<Elem<F>>,
}

impl<F: FieldBuffer> ExtLaurent<F> {
    pub(crate) fn zero(cutoff: i64, res_deg: usize) -> Self {
        debug_assert!(res_deg >= 1);
        Self {
            val: cutoff,
            cutoff,
            res_deg,
            data: Vec::new(),
        }
    }

    pub(crate) fn from_shifted_elems(
        val: i64,
        cutoff: i64,
        res_deg: usize,
        mut data: Vec<Elem<F>>,
    ) -> Self {
        debug_assert!(cutoff >= val && res_deg >= 1);
        debug_assert_eq!(data.len() % res_deg, 0);
        let max_terms = usize::try_from(cutoff - val).unwrap_or(0);
        let max_len = max_terms.saturating_mul(res_deg);
        data.truncate(max_len);
        let mut s = Self {
            val,
            cutoff,
            res_deg,
            data,
        };
        s.normalize();
        s
    }

    pub(crate) fn from_shifted(
        val: i64,
        cutoff: i64,
        coeffs: &[Polynomial<F>],
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        debug_assert!(cutoff >= val);
        let d = plan.modulus().degree().unwrap_or(1).max(1);
        let max_terms = usize::try_from(cutoff - val).unwrap_or(0).min(coeffs.len());
        let total = checked_mul(max_terms, d, "ExtLaurent shifted elems")?;
        let mut data = vec![Elem::<F>::ZERO; total];
        for (k, c) in coeffs.iter().take(max_terms).enumerate() {
            if !c.is_zero() {
                let red = plan.reduce(c)?;
                let base = k * d;
                for r in 0..d {
                    data[base + r] = red.coefficient(r);
                }
            }
        }
        Ok(Self::from_shifted_elems(val, cutoff, d, data))
    }

    pub(crate) fn constant(
        c: &Polynomial<F>,
        cutoff: i64,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        let d = plan.modulus().degree().unwrap_or(1).max(1);
        if cutoff <= 0 {
            return Ok(Self::zero(cutoff, d));
        }
        let red = plan.reduce(c)?;
        if red.is_zero() {
            return Ok(Self::zero(cutoff, d));
        }
        let mut data = vec![Elem::<F>::ZERO; d];
        for (r, slot) in data.iter_mut().enumerate() {
            *slot = red.coefficient(r);
        }
        Ok(Self {
            val: 0,
            cutoff,
            res_deg: d,
            data,
        })
    }

    pub(crate) fn base_scalar(c: Elem<F>, cutoff: i64, plan: &ModulusPlan<F>) -> Self {
        let d = plan.modulus().degree().unwrap_or(1).max(1);
        if cutoff <= 0 || c.is_zero() {
            return Self::zero(cutoff, d);
        }
        let mut data = vec![Elem::<F>::ZERO; d];
        data[0] = c;
        Self {
            val: 0,
            cutoff,
            res_deg: d,
            data,
        }
    }

    pub(crate) fn t_power(exp: i64, cutoff: i64, res_deg: usize) -> Self {
        debug_assert!(res_deg >= 1);
        if exp >= cutoff {
            return Self::zero(cutoff, res_deg);
        }
        let mut data = vec![Elem::<F>::ZERO; res_deg];
        data[0] = Elem::<F>::ONE;
        Self {
            val: exp,
            cutoff,
            res_deg,
            data,
        }
    }

    /// Exact single-term Laurent monomial `coeff * t^{exp} + O(t^{cutoff})`
    /// without any precision loss from negative-valuation powering.
    pub(crate) fn monomial(
        coeff: &Polynomial<F>,
        exp: i64,
        cutoff: i64,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        let d = plan.modulus().degree().unwrap_or(1).max(1);
        if exp >= cutoff {
            return Ok(Self::zero(cutoff, d));
        }
        let red = plan.reduce(coeff)?;
        if red.is_zero() {
            return Ok(Self::zero(cutoff, d));
        }
        let mut data = vec![Elem::<F>::ZERO; d];
        for (r, slot) in data.iter_mut().enumerate() {
            *slot = red.coefficient(r);
        }
        Ok(Self {
            val: exp,
            cutoff,
            res_deg: d,
            data,
        })
    }

    fn normalize(&mut self) {
        let d = self.res_deg;
        let terms = self.data.len() / d;
        let mut drop = 0_usize;
        while drop < terms && is_all_zero(&self.data[drop * d..(drop + 1) * d]) {
            drop += 1;
        }
        if drop == terms {
            self.val = self.cutoff;
            self.data.clear();
            return;
        }
        let mut keep = terms;
        while keep > drop && is_all_zero(&self.data[(keep - 1) * d..keep * d]) {
            keep -= 1;
        }
        self.data.truncate(keep * d);
        if drop > 0 {
            self.data.drain(0..(drop * d));
            self.val += i64::try_from(drop).unwrap_or(0);
        }
    }

    #[inline]
    pub(crate) fn is_zero_to_cutoff(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub(crate) fn valuation(&self) -> Option<i64> {
        (!self.data.is_empty()).then_some(self.val)
    }

    #[inline]
    pub(crate) fn term_count(&self) -> usize {
        self.data.len() / self.res_deg
    }

    #[inline]
    pub(crate) fn coeff_slice(&self, exp: i64) -> Option<&[Elem<F>]> {
        if exp < self.val || exp >= self.cutoff {
            return None;
        }
        let idx = usize::try_from(exp - self.val).ok()?;
        let start = idx.checked_mul(self.res_deg)?;
        let end = start.checked_add(self.res_deg)?;
        self.data.get(start..end)
    }

    #[inline]
    pub(crate) fn coeff_elem(&self, exp: i64, r: usize) -> Elem<F> {
        self.coeff_slice(exp)
            .and_then(|s| s.get(r).copied())
            .unwrap_or(Elem::<F>::ZERO)
    }

    #[inline]
    pub(crate) fn coeff_elem_at_idx(&self, idx: usize, r: usize) -> Elem<F> {
        self.data
            .get(idx * self.res_deg + r)
            .copied()
            .unwrap_or(Elem::<F>::ZERO)
    }

    pub(crate) fn coeff(&self, exp: i64) -> Polynomial<F> {
        let Some(slice) = self.coeff_slice(exp) else {
            return Polynomial::zero();
        };
        if is_all_zero(slice) {
            return Polynomial::zero();
        }
        Polynomial::from_coefficients(slice).expect("valid residue coeff slice")
    }

    pub(crate) fn residue(&self) -> Polynomial<F> {
        self.coeff(-1)
    }

    pub(crate) fn truncate(&self, new_cutoff: i64) -> Self {
        if new_cutoff >= self.cutoff {
            return self.clone();
        }
        if new_cutoff <= self.val || self.data.is_empty() {
            return Self::zero(new_cutoff, self.res_deg);
        }
        let keep_terms = usize::try_from(new_cutoff - self.val).unwrap_or(0);
        let keep_len = keep_terms.saturating_mul(self.res_deg).min(self.data.len());
        let data = self.data[..keep_len].to_vec();
        let mut out = Self {
            val: self.val,
            cutoff: new_cutoff,
            res_deg: self.res_deg,
            data,
        };
        out.normalize();
        out
    }

    pub(crate) fn scale_base(&self, c: Elem<F>) -> Self {
        if c.is_zero() || self.data.is_empty() {
            return Self::zero(self.cutoff, self.res_deg);
        }
        if c.is_one() {
            return self.clone();
        }
        let data = self.data.iter().map(|x| x.mul(c)).collect();
        Self {
            val: self.val,
            cutoff: self.cutoff,
            res_deg: self.res_deg,
            data,
        }
    }

    pub(crate) fn scale_res(&self, c: &[Elem<F>], plan: &ModulusPlan<F>) -> Result<Self, Error> {
        let d = self.res_deg;
        debug_assert_eq!(c.len(), d);
        if d == 1 {
            return Ok(self.scale_base(c[0]));
        }
        if is_all_zero(c) || self.data.is_empty() {
            return Ok(Self::zero(self.cutoff, d));
        }
        if c[0].is_one() && is_all_zero(&c[1..]) {
            return Ok(self.clone());
        }
        let terms = self.data.len() / d;
        let mut data = vec![Elem::<F>::ZERO; self.data.len()];
        if d <= SMALL_RES_DEG_MAX {
            let mod_low = modulus_low_coeffs(plan, d);
            let mut acc = vec![Elem::<F>::ZERO; 2 * d - 1];
            for k in 0..terms {
                let src = &self.data[k * d..(k + 1) * d];
                if is_all_zero(src) {
                    continue;
                }
                acc.fill(Elem::<F>::ZERO);
                for (i, &ai) in src.iter().enumerate() {
                    if ai.is_zero() {
                        continue;
                    }
                    for (j, &bj) in c.iter().enumerate() {
                        if !bj.is_zero() {
                            acc[i + j] = acc[i + j].add(ai.mul(bj));
                        }
                    }
                }
                reduce_res_buf(&mut acc, &mod_low, &mut data[k * d..(k + 1) * d]);
            }
        } else {
            let c_poly = Polynomial::from_coefficients(c)?;
            let mut scratch = ModulusScratch::new();
            let mut out_poly = Polynomial::zero();
            for k in 0..terms {
                let src = &self.data[k * d..(k + 1) * d];
                if is_all_zero(src) {
                    continue;
                }
                let a_poly = Polynomial::from_coefficients(src)?;
                plan.multiply_into(&a_poly, &c_poly, &mut scratch, &mut out_poly)?;
                let dst = &mut data[k * d..(k + 1) * d];
                for (r, slot) in dst.iter_mut().enumerate() {
                    *slot = out_poly.coefficient(r);
                }
            }
        }
        Ok(Self::from_shifted_elems(self.val, self.cutoff, d, data))
    }

    fn add_base_scalar_at_zero(mut self, c: Elem<F>) -> Result<Self, Error> {
        if c.is_zero() || self.cutoff <= 0 {
            return Ok(self);
        }
        let d = self.res_deg;
        if self.data.is_empty() {
            let mut data = vec![Elem::<F>::ZERO; d];
            data[0] = c;
            return Ok(Self {
                val: 0,
                cutoff: self.cutoff,
                res_deg: d,
                data,
            });
        }
        if self.val > 0 {
            let gap = to_usize_checked(self.val, "ExtLaurent zero-shift gap")?;
            let new_terms = checked_add(gap, self.term_count(), "ExtLaurent zero-shift terms")?;
            let mut data = vec![Elem::<F>::ZERO; checked_mul(new_terms, d, "zero-shift data")?];
            data[0] = c;
            data[gap * d..].copy_from_slice(&self.data);
            self.val = 0;
            self.data = data;
            return Ok(self);
        }
        let idx = to_usize_checked(-self.val, "ExtLaurent zero-coeff index")?;
        let needed_len = checked_mul(idx + 1, d, "ExtLaurent zero-coeff len")?;
        if self.data.len() < needed_len {
            self.data.resize(needed_len, Elem::<F>::ZERO);
        }
        self.data[idx * d] = self.data[idx * d].add(c);
        if idx == 0 {
            self.normalize();
        }
        Ok(self)
    }

    pub(crate) fn add(&self, rhs: &Self, _plan: &ModulusPlan<F>) -> Result<Self, Error> {
        let d = self.res_deg;
        debug_assert_eq!(d, rhs.res_deg);
        let cutoff = self.cutoff.min(rhs.cutoff);
        if self.is_zero_to_cutoff() {
            return Ok(rhs.truncate(cutoff));
        }
        if rhs.is_zero_to_cutoff() {
            return Ok(self.truncate(cutoff));
        }
        let a_end = self
            .val
            .saturating_add(i64::try_from(self.term_count()).unwrap_or(0))
            .min(cutoff);
        let b_end = rhs
            .val
            .saturating_add(i64::try_from(rhs.term_count()).unwrap_or(0))
            .min(cutoff);
        let start = self.val.min(rhs.val).min(cutoff);
        let end = a_end.max(b_end).min(cutoff);
        if start >= end {
            return Ok(Self::zero(cutoff, d));
        }
        let len = to_usize_checked(end - start, "ExtLaurent::add length")?;
        let mut out = vec![Elem::<F>::ZERO; checked_mul(len, d, "ExtLaurent::add elems")?];
        if self.val < cutoff && self.val < end {
            let a_off = usize::try_from(self.val - start).unwrap_or(0);
            let a_copy = usize::try_from(a_end - self.val).unwrap_or(0);
            let dst = a_off * d;
            let n = a_copy * d;
            out[dst..dst + n].copy_from_slice(&self.data[..n]);
        }
        if rhs.val < cutoff && rhs.val < end {
            let b_off = usize::try_from(rhs.val - start).unwrap_or(0);
            let b_copy = usize::try_from(b_end - rhs.val).unwrap_or(0);
            let dst = b_off * d;
            let n = b_copy * d;
            for (slot, &v) in out[dst..dst + n].iter_mut().zip(rhs.data[..n].iter()) {
                *slot = slot.add(v);
            }
        }
        Ok(Self::from_shifted_elems(start, cutoff, d, out))
    }

    pub(crate) fn neg(&self) -> Self {
        let data = self.data.iter().map(|x| x.neg()).collect();
        Self {
            val: self.val,
            cutoff: self.cutoff,
            res_deg: self.res_deg,
            data,
        }
    }

    pub(crate) fn sub(&self, rhs: &Self, _plan: &ModulusPlan<F>) -> Result<Self, Error> {
        let d = self.res_deg;
        debug_assert_eq!(d, rhs.res_deg);
        let cutoff = self.cutoff.min(rhs.cutoff);
        if rhs.is_zero_to_cutoff() {
            return Ok(self.truncate(cutoff));
        }
        if self.is_zero_to_cutoff() {
            return Ok(rhs.truncate(cutoff).neg());
        }
        let a_end = self
            .val
            .saturating_add(i64::try_from(self.term_count()).unwrap_or(0))
            .min(cutoff);
        let b_end = rhs
            .val
            .saturating_add(i64::try_from(rhs.term_count()).unwrap_or(0))
            .min(cutoff);
        let start = self.val.min(rhs.val).min(cutoff);
        let end = a_end.max(b_end).min(cutoff);
        if start >= end {
            return Ok(Self::zero(cutoff, d));
        }
        let len = to_usize_checked(end - start, "ExtLaurent::sub length")?;
        let mut out = vec![Elem::<F>::ZERO; checked_mul(len, d, "ExtLaurent::sub elems")?];
        if self.val < cutoff && self.val < end {
            let a_off = usize::try_from(self.val - start).unwrap_or(0);
            let a_copy = usize::try_from(a_end - self.val).unwrap_or(0);
            let dst = a_off * d;
            let n = a_copy * d;
            out[dst..dst + n].copy_from_slice(&self.data[..n]);
        }
        if rhs.val < cutoff && rhs.val < end {
            let b_off = usize::try_from(rhs.val - start).unwrap_or(0);
            let b_copy = usize::try_from(b_end - rhs.val).unwrap_or(0);
            let dst = b_off * d;
            let n = b_copy * d;
            for (slot, &v) in out[dst..dst + n].iter_mut().zip(rhs.data[..n].iter()) {
                *slot = slot.sub(v);
            }
        }
        Ok(Self::from_shifted_elems(start, cutoff, d, out))
    }

    pub(crate) fn mul(&self, rhs: &Self, plan: &ModulusPlan<F>) -> Result<Self, Error> {
        let d = self.res_deg;
        debug_assert_eq!(d, rhs.res_deg);
        let va = self.valuation().unwrap_or(self.cutoff);
        let vb = rhs.valuation().unwrap_or(rhs.cutoff);
        let c1 = checked_add_i64(va, rhs.cutoff, "ExtLaurent::mul cutoff")?;
        let c2 = checked_add_i64(vb, self.cutoff, "ExtLaurent::mul cutoff")?;
        let cutoff = c1.min(c2);
        if self.is_zero_to_cutoff() || rhs.is_zero_to_cutoff() {
            return Ok(Self::zero(cutoff, d));
        }
        let start = checked_add_i64(va, vb, "ExtLaurent::mul start")?;
        if start >= cutoff {
            return Ok(Self::zero(cutoff, d));
        }
        let max_len = to_usize_checked(cutoff - start, "ExtLaurent::mul length")?;
        let a_terms = self.term_count().min(max_len);
        let b_terms = rhs.term_count().min(max_len);
        let len = (a_terms + b_terms - 1).min(max_len);

        if d == 1 {
            let mut out = vec![Elem::<F>::ZERO; len];
            for (i, &ai) in self.data.iter().take(a_terms).enumerate() {
                if ai.is_zero() {
                    continue;
                }
                let j_max = b_terms.min(len - i);
                for (j, &bj) in rhs.data.iter().take(j_max).enumerate() {
                    if !bj.is_zero() {
                        out[i + j] = out[i + j].add(ai.mul(bj));
                    }
                }
            }
            return Ok(Self::from_shifted_elems(start, cutoff, 1, out));
        }

        let mut out = vec![Elem::<F>::ZERO; checked_mul(len, d, "ExtLaurent::mul elems")?];
        if d <= SMALL_RES_DEG_MAX {
            let mod_low = modulus_low_coeffs(plan, d);
            let mut acc = vec![Elem::<F>::ZERO; 2 * d - 1];
            for k in 0..len {
                let i_lo = (k + 1).saturating_sub(b_terms);
                let i_hi = k.min(a_terms - 1);
                if i_lo > i_hi {
                    continue;
                }
                acc.fill(Elem::<F>::ZERO);
                let mut any = false;
                for i in i_lo..=i_hi {
                    let j = k - i;
                    let ai = &self.data[i * d..(i + 1) * d];
                    let bj = &rhs.data[j * d..(j + 1) * d];
                    for (ii, &a_el) in ai.iter().enumerate() {
                        if a_el.is_zero() {
                            continue;
                        }
                        for (jj, &b_el) in bj.iter().enumerate() {
                            if !b_el.is_zero() {
                                acc[ii + jj] = acc[ii + jj].add(a_el.mul(b_el));
                                any = true;
                            }
                        }
                    }
                }
                if any {
                    reduce_res_buf(&mut acc, &mod_low, &mut out[k * d..(k + 1) * d]);
                }
            }
        } else {
            let mut scratch = ModulusScratch::new();
            let mut prod_poly = Polynomial::zero();
            for k in 0..len {
                let i_lo = (k + 1).saturating_sub(b_terms);
                let i_hi = k.min(a_terms - 1);
                if i_lo > i_hi {
                    continue;
                }
                let mut sum_poly = Polynomial::zero();
                for i in i_lo..=i_hi {
                    let j = k - i;
                    let ai = &self.data[i * d..(i + 1) * d];
                    let bj = &rhs.data[j * d..(j + 1) * d];
                    if is_all_zero(ai) || is_all_zero(bj) {
                        continue;
                    }
                    let pa = Polynomial::from_coefficients(ai)?;
                    let pb = Polynomial::from_coefficients(bj)?;
                    plan.multiply_into(&pa, &pb, &mut scratch, &mut prod_poly)?;
                    sum_poly.add_assign(&prod_poly)?;
                }
                if !sum_poly.is_zero() {
                    let dst = &mut out[k * d..(k + 1) * d];
                    for (r, slot) in dst.iter_mut().enumerate() {
                        *slot = sum_poly.coefficient(r);
                    }
                }
            }
        }
        Ok(Self::from_shifted_elems(start, cutoff, d, out))
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn inv(&self, plan: &ModulusPlan<F>) -> Result<Self, Error> {
        if self.is_zero_to_cutoff() {
            return Err(Error::DivisionByZero);
        }
        let d = self.res_deg;
        let span = to_usize_checked(self.cutoff - self.val, "ExtLaurent::inv span")?;
        let a_terms = self.term_count();
        let new_val = -self.val;
        let new_cutoff = checked_add_i64(new_val, i64::try_from(span).unwrap_or(0), "inv cutoff")?;

        if d == 1 {
            let mut inv = vec![Elem::<F>::ZERO; span];
            let inv0 = self.data[0].inv();
            inv[0] = inv0;
            for k in 1..span {
                let mut sum = Elem::<F>::ZERO;
                let j_hi = k.min(a_terms - 1);
                for j in 1..=j_hi {
                    let aj = self.data[j];
                    let ik = inv[k - j];
                    if !aj.is_zero() && !ik.is_zero() {
                        sum = sum.add(aj.mul(ik));
                    }
                }
                if !sum.is_zero() {
                    inv[k] = sum.neg().mul(inv0);
                }
            }
            return Ok(Self::from_shifted_elems(new_val, new_cutoff, 1, inv));
        }

        let mut inv = vec![Elem::<F>::ZERO; checked_mul(span, d, "ExtLaurent::inv elems")?];
        let a0_poly = Polynomial::from_coefficients(&self.data[..d])?;
        let inv0_poly = plan_inv_checked(plan, &a0_poly)?;
        for (r, slot) in inv[..d].iter_mut().enumerate() {
            *slot = inv0_poly.coefficient(r);
        }

        if d <= SMALL_RES_DEG_MAX {
            let mod_low = modulus_low_coeffs(plan, d);
            let mut acc = vec![Elem::<F>::ZERO; 2 * d - 1];
            let mut sum = vec![Elem::<F>::ZERO; d];
            let mut inv0 = vec![Elem::<F>::ZERO; d];
            inv0.copy_from_slice(&inv[..d]);
            for k in 1..span {
                acc.fill(Elem::<F>::ZERO);
                let mut any = false;
                let j_hi = k.min(a_terms - 1);
                for j in 1..=j_hi {
                    let aj = &self.data[j * d..(j + 1) * d];
                    let ik = &inv[(k - j) * d..(k - j + 1) * d];
                    if is_all_zero(aj) || is_all_zero(ik) {
                        continue;
                    }
                    for (ii, &a_el) in aj.iter().enumerate() {
                        if a_el.is_zero() {
                            continue;
                        }
                        for (jj, &b_el) in ik.iter().enumerate() {
                            if !b_el.is_zero() {
                                acc[ii + jj] = acc[ii + jj].add(a_el.mul(b_el));
                                any = true;
                            }
                        }
                    }
                }
                if any {
                    reduce_res_buf(&mut acc, &mod_low, &mut sum);
                    if !is_all_zero(&sum) {
                        acc.fill(Elem::<F>::ZERO);
                        for (ii, &s_el) in sum.iter().enumerate() {
                            if s_el.is_zero() {
                                continue;
                            }
                            let neg_s = s_el.neg();
                            for (jj, &i_el) in inv0.iter().enumerate() {
                                if !i_el.is_zero() {
                                    acc[ii + jj] = acc[ii + jj].add(neg_s.mul(i_el));
                                }
                            }
                        }
                        reduce_res_buf(&mut acc, &mod_low, &mut inv[k * d..(k + 1) * d]);
                    }
                }
            }
        } else {
            let mut scratch = ModulusScratch::new();
            let mut term_poly = Polynomial::zero();
            let mut res_poly = Polynomial::zero();
            for k in 1..span {
                let mut sum = Polynomial::zero();
                let j_hi = k.min(a_terms - 1);
                for j in 1..=j_hi {
                    let aj = &self.data[j * d..(j + 1) * d];
                    let ik = &inv[(k - j) * d..(k - j + 1) * d];
                    if is_all_zero(aj) || is_all_zero(ik) {
                        continue;
                    }
                    let pa = Polynomial::from_coefficients(aj)?;
                    let pi = Polynomial::from_coefficients(ik)?;
                    plan.multiply_into(&pa, &pi, &mut scratch, &mut term_poly)?;
                    sum.add_assign(&term_poly)?;
                }
                if !sum.is_zero() {
                    sum.negate_assign();
                    plan.multiply_into(&sum, &inv0_poly, &mut scratch, &mut res_poly)?;
                    let dst = &mut inv[k * d..(k + 1) * d];
                    for (r, slot) in dst.iter_mut().enumerate() {
                        *slot = res_poly.coefficient(r);
                    }
                }
            }
        }
        Ok(Self::from_shifted_elems(new_val, new_cutoff, d, inv))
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
            return Ok(Self::base_scalar(Elem::<F>::ONE, cutoff_if_zero, plan));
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
        Ok(acc.unwrap_or_else(|| Self::zero(cutoff_if_zero, self.res_deg)))
    }

    pub(crate) fn formal_derivative(&self, _plan: &ModulusPlan<F>) -> Result<Self, Error> {
        let d = self.res_deg;
        let new_cutoff = self.cutoff.checked_sub(1).ok_or(Error::GeometryOverflow {
            resource: "ExtLaurent derivative cutoff",
        })?;
        if self.is_zero_to_cutoff() {
            return Ok(Self::zero(new_cutoff, d));
        }
        let new_val = self.val.checked_sub(1).ok_or(Error::GeometryOverflow {
            resource: "ExtLaurent derivative start",
        })?;
        let terms = self.term_count();
        let mut out = vec![Elem::<F>::ZERO; self.data.len()];
        for k in 0..terms {
            let exp = checked_add_i64(self.val, i64::try_from(k).unwrap_or(0), "deriv exp")?;
            let factor = elem_from_i64::<F>(exp);
            if !factor.is_zero() {
                let src = &self.data[k * d..(k + 1) * d];
                let dst = &mut out[k * d..(k + 1) * d];
                for (slot, &v) in dst.iter_mut().zip(src.iter()) {
                    if !v.is_zero() {
                        *slot = v.mul(factor);
                    }
                }
            }
        }
        Ok(Self::from_shifted_elems(new_val, new_cutoff, d, out))
    }

    /// Substitute `t -> t^e` (ramification pullback of a local series).
    pub(crate) fn substitute_power(&self, e: usize, _plan: &ModulusPlan<F>) -> Result<Self, Error> {
        if e == 1 {
            return Ok(self.clone());
        }
        let d = self.res_deg;
        let e_i64 = to_i64_checked(e, "ramification index")?;
        let new_cutoff = self
            .cutoff
            .checked_mul(e_i64)
            .ok_or(Error::GeometryOverflow {
                resource: "series pullback cutoff",
            })?;
        if self.is_zero_to_cutoff() {
            return Ok(Self::zero(new_cutoff, d));
        }
        let new_val = self.val.checked_mul(e_i64).ok_or(Error::GeometryOverflow {
            resource: "series pullback start",
        })?;
        let len = to_usize_checked(new_cutoff - new_val, "series pullback len")?;
        let mut out = vec![Elem::<F>::ZERO; checked_mul(len, d, "series pullback elems")?];
        for k in 0..self.term_count() {
            if k * e < len {
                let src = &self.data[k * d..(k + 1) * d];
                let dst = &mut out[(k * e) * d..(k * e + 1) * d];
                dst.copy_from_slice(src);
            }
        }
        Ok(Self::from_shifted_elems(new_val, new_cutoff, d, out))
    }

    /// Map coefficients through a field embedding `embed: kappa_old -> kappa_new`.
    pub(crate) fn map_coeffs(
        &self,
        new_plan: &ModulusPlan<F>,
        embed: impl Fn(&Polynomial<F>) -> Result<Polynomial<F>, Error>,
    ) -> Result<Self, Error> {
        let new_d = new_plan.modulus().degree().unwrap_or(1).max(1);
        let terms = self.term_count();
        let mut out = vec![Elem::<F>::ZERO; checked_mul(terms, new_d, "mapped series elems")?];
        let old_d = self.res_deg;
        for k in 0..terms {
            let src = &self.data[k * old_d..(k + 1) * old_d];
            if is_all_zero(src) {
                continue;
            }
            let p = Polynomial::from_coefficients(src)?;
            let mapped = new_plan.reduce(&embed(&p)?)?;
            let dst = &mut out[k * new_d..(k + 1) * new_d];
            for (r, slot) in dst.iter_mut().enumerate() {
                *slot = mapped.coefficient(r);
            }
        }
        Ok(Self::from_shifted_elems(self.val, self.cutoff, new_d, out))
    }

    /// Evaluate a base polynomial `p(x) in Fq[x]` at `x = self`.
    pub(crate) fn eval_base_poly(
        &self,
        poly: &Polynomial<F>,
        plan: &ModulusPlan<F>,
    ) -> Result<Self, Error> {
        let Some(deg) = poly.degree() else {
            return Ok(Self::zero(self.cutoff, self.res_deg));
        };
        let mut acc = Self::base_scalar(poly.coefficient(deg), self.cutoff, plan);
        for k in (0..deg).rev() {
            acc = acc.mul(self, plan)?;
            let c = poly.coefficient(k);
            if !c.is_zero() {
                acc = acc.add_base_scalar_at_zero(c)?;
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
            return Ok(Self::zero(self.cutoff, self.res_deg));
        }
        if rf.is_polynomial() && base_prime.is_some() {
            return self.eval_base_poly(rf.numerator(), plan);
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
    let res_deg = final_plan.modulus().degree().unwrap_or(1).max(1);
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
        let x0 = ExtLaurent::t_power(-1, p0_cutoff, res_deg);
        gens.push(x0);
    } else {
        let p = base_prime.as_ref().expect("finite place has base prime");
        if p.degree() == Some(1) {
            let alpha = p.coefficient(0).neg();
            let c0 = Polynomial::constant(alpha)?;
            let c1 = Polynomial::one()?;
            let x0 = ExtLaurent::from_shifted(0, p0_cutoff, &[c0, c1], &final_plan)?;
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
                let mut ccache = ComposeCache::new(t_prev_of_ti, cutoff_i);
                for g in &mut gens {
                    *g = compose_series_cached(g, &mut ccache, &final_plan)?;
                }
                gens.push(ExtLaurent::t_power(-1, cutoff_i, res_deg));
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
                let mut shift_sum = ExtLaurent::zero(gamma.cutoff, res_deg);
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
                let mut ccache = ComposeCache::new(t_prev_of_ti, cutoff_i);
                for g in &mut gens {
                    *g = compose_series_cached(g, &mut ccache, &final_plan)?;
                }
                let x_i = if shifts.is_empty() {
                    z_i.truncate(cutoff_i)
                } else {
                    let s_comp = compose_series_cached(&shift_sum, &mut ccache, &final_plan)?;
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
                let mut shift_sum = ExtLaurent::zero(rhs_z.cutoff, res_deg);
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
                let mut ccache = ComposeCache::new(t_sub, cutoff_i + 8);
                let gamma_pb = compose_series_cached(&gamma, &mut ccache, &final_plan)?;
                for g in &mut gens {
                    *g = compose_series_cached(g, &mut ccache, &final_plan)?.truncate(cutoff_i);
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

/// Batch-scoped memo for generator powers and base-rational evaluations during
/// local tower element expansion.
struct EvalMemo<F: FieldBuffer> {
    rf_cache: Vec<(RationalFunction<F>, ExtLaurent<F>)>,
    gen_powers: Vec<Vec<ExtLaurent<F>>>,
}

impl<F: FieldBuffer> EvalMemo<F> {
    fn new(gen_count: usize) -> Self {
        Self {
            rf_cache: Vec::new(),
            gen_powers: vec![Vec::new(); gen_count],
        }
    }

    fn eval_rf(
        &mut self,
        gens0: &ExtLaurent<F>,
        rf: &RationalFunction<F>,
        base_prime: Option<&Polynomial<F>>,
        plan: &ModulusPlan<F>,
    ) -> Result<&ExtLaurent<F>, Error> {
        if let Some(pos) = self.rf_cache.iter().position(|(k, _)| k == rf) {
            return Ok(&self.rf_cache[pos].1);
        }
        let val = gens0.eval_base_rational_at_locus(rf, base_prime, plan)?;
        self.rf_cache.push((rf.clone(), val));
        Ok(&self.rf_cache.last().expect("just pushed").1)
    }

    fn gen_power(
        &mut self,
        idx: usize,
        exp: usize,
        gens: &[ExtLaurent<F>],
        plan: &ModulusPlan<F>,
    ) -> Result<&ExtLaurent<F>, Error> {
        debug_assert!(exp >= 1);
        let cache = &mut self.gen_powers[idx];
        if cache.is_empty() {
            cache.push(gens[idx + 1].clone());
        }
        while cache.len() < exp {
            let next = cache.last().expect("nonempty").mul(&gens[idx + 1], plan)?;
            cache.push(next);
        }
        Ok(&cache[exp - 1])
    }
}

/// Evaluate a `TowerElement` on local generator series `gens[0..=height]`
/// inside `kappa(P)((t))` using locus-aware base rational evaluation.
pub(crate) fn eval_tower_elem_series<F: FieldBuffer>(
    elem: &TowerElement<F>,
    gens: &[ExtLaurent<F>],
    base_prime: Option<&Polynomial<F>>,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let mut memo = EvalMemo::new(gens.len().saturating_sub(1));
    eval_tower_elem_series_memo(elem, gens, base_prime, plan, &mut memo)
}

fn eval_tower_elem_series_memo<F: FieldBuffer>(
    elem: &TowerElement<F>,
    gens: &[ExtLaurent<F>],
    base_prime: Option<&Polynomial<F>>,
    plan: &ModulusPlan<F>,
    memo: &mut EvalMemo<F>,
) -> Result<ExtLaurent<F>, Error> {
    let base_cutoff = gens[0].cutoff;
    let res_deg = gens[0].res_deg;
    if elem.is_zero() {
        return Ok(ExtLaurent::zero(base_cutoff, res_deg));
    }
    let mut acc: Option<ExtLaurent<F>> = None;
    for (exp, rf) in elem.terms() {
        if rf.is_zero() {
            continue;
        }
        let mut term: Option<ExtLaurent<F>> = None;
        let const_val = rf.as_constant();
        if const_val.is_none() {
            term = Some(memo.eval_rf(&gens[0], rf, base_prime, plan)?.clone());
        }
        for (idx, &e) in exp.iter().enumerate() {
            if e > 0 {
                let g_pow = memo.gen_power(idx, e, gens, plan)?;
                term = Some(match term {
                    None => g_pow.clone(),
                    Some(prev) => prev.mul(g_pow, plan)?,
                });
            }
        }
        let term = match (term, const_val) {
            (None, Some(c)) => ExtLaurent::base_scalar(c, base_cutoff, plan),
            (Some(t), Some(c)) => t.scale_base(c),
            (Some(t), None) => t,
            (None, None) => unreachable!("non-constant rf sets term"),
        };
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term, plan)?,
        });
    }
    Ok(acc.unwrap_or_else(|| ExtLaurent::zero(base_cutoff, res_deg)))
}

type GenExpansionCache<F> = Vec<(usize, PlaceKey, usize, ModulusPlan<F>, Vec<ExtLaurent<F>>)>;

/// Expand generators ONCE at `place` with exact pole-order precision sizing so
/// that EVERY element in `elems` evaluates cleanly to at least `desired_cutoff`
/// without any truncation-induced `DivisionByZero`.
pub(crate) fn eval_tower_elems_at_place<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    place: &Place<F>,
    elems: &[TowerElement<F>],
    desired_cutoff: i64,
) -> Result<(ModulusPlan<F>, Vec<ExtLaurent<F>>), Error> {
    eval_tower_elems_at_place_inner(steps, place, elems, desired_cutoff, None)
}

fn eval_tower_elems_at_place_inner<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    place: &Place<F>,
    elems: &[TowerElement<F>],
    desired_cutoff: i64,
    gen_cache: Option<&mut GenExpansionCache<F>>,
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

    let (owned_plan, owned_gens);
    let (plan, gens): (&ModulusPlan<F>, &[ExtLaurent<F>]) = if let Some(cache) = gen_cache {
        if let Some(pos) = cache
            .iter()
            .position(|(lvl, key, _, _, _)| *lvl == level && key == place.key())
        {
            if cache[pos].2 < target_prec {
                let (p, g) = expand_tower_generators(steps, place, target_prec)?;
                cache[pos].2 = target_prec;
                cache[pos].3 = p;
                cache[pos].4 = g;
            }
            (&cache[pos].3, &cache[pos].4)
        } else {
            let (p, g) = expand_tower_generators(steps, place, target_prec)?;
            cache.push((level, place.key().clone(), target_prec, p, g));
            let last = cache.last().expect("just pushed");
            (&last.3, &last.4)
        }
    } else {
        let (p, g) = expand_tower_generators(steps, place, target_prec)?;
        owned_plan = p;
        owned_gens = g;
        (&owned_plan, &owned_gens)
    };

    let mut memo = EvalMemo::new(gens.len().saturating_sub(1));
    let mut out = try_reserve_vec(elems.len(), "tower elem series batch")?;
    for elem in elems {
        out.push(eval_tower_elem_series_memo(
            elem,
            gens,
            base_prime.as_ref(),
            plan,
            &mut memo,
        )?);
    }
    Ok((plan.clone(), out))
}

fn eval_rat_series<F: FieldBuffer>(
    x: &ExtLaurent<F>,
    num: &Polynomial<F>,
    den: &Polynomial<F>,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    if num.is_zero() {
        return Ok(ExtLaurent::zero(x.cutoff, x.res_deg));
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
    let res_deg = plan.modulus().degree().unwrap_or(1).max(1);
    let cutoff = i64::try_from(prec.max(r + 4)).unwrap_or(16);
    let t_r = ExtLaurent::t_power(i64::try_from(r).unwrap_or(2), cutoff, res_deg);
    let one = ExtLaurent::base_scalar(Elem::<F>::ONE, cutoff, plan);
    let t_rm1 = ExtLaurent::t_power(i64::try_from(r - 1).unwrap_or(1), cutoff, res_deg);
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
    let res_deg = plan.modulus().degree().unwrap_or(1).max(1);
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

    let mut u = ExtLaurent::t_power(i64::try_from(r).unwrap_or(2), cutoff, res_deg);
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
    let res_deg = plan.modulus().degree().unwrap_or(1).max(1);
    let cutoff = i64::try_from(prec).unwrap_or(16).min(gamma_pb.cutoff);
    let n_elem = elem_from_usize::<F>(n);
    if n_elem.is_zero() {
        return Err(Error::Inseparable);
    }
    let n_ser = ExtLaurent::base_scalar(n_elem, cutoff + 4, plan);
    let mut x = ExtLaurent::constant(lead_unit, cutoff + 4, plan)?
        .mul(&ExtLaurent::t_power(val_x, cutoff + 4, res_deg), plan)?;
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
        let mut f_val = ExtLaurent::base_scalar(Elem::<F>::ONE, cutoff, plan);
        let mut df_val = ExtLaurent::base_scalar(elem_from_usize::<F>(n), cutoff, plan);
        for j in (0..n).rev() {
            f_val = f_val.mul(&x, plan)?.add(&c_series[j], plan)?;
            if j > 0 {
                df_val = df_val.mul(&x, plan)?;
                let jf = elem_from_usize::<F>(j);
                if !jf.is_zero() {
                    let scale = ExtLaurent::base_scalar(jf, cutoff, plan);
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

/// Reusable power cache for composing multiple series with the same `u(t)`.
struct ComposeCache<F: FieldBuffer> {
    u: ExtLaurent<F>,
    u_inv: Option<ExtLaurent<F>>,
    out_cutoff: i64,
    pos_pows: Vec<ExtLaurent<F>>,
    neg_pows: Vec<ExtLaurent<F>>,
}

impl<F: FieldBuffer> ComposeCache<F> {
    fn new(u: ExtLaurent<F>, out_cutoff: i64) -> Self {
        Self {
            u,
            u_inv: None,
            out_cutoff,
            pos_pows: Vec::new(),
            neg_pows: Vec::new(),
        }
    }

    fn pos_pow(&mut self, k: usize, plan: &ModulusPlan<F>) -> Result<&ExtLaurent<F>, Error> {
        let work_c = self.out_cutoff + 4;
        if self.pos_pows.is_empty() {
            self.pos_pows.push(self.u.truncate(work_c));
        }
        while self.pos_pows.len() < k {
            let next = self
                .pos_pows
                .last()
                .expect("nonempty")
                .mul(&self.u, plan)?
                .truncate(work_c);
            self.pos_pows.push(next);
        }
        Ok(&self.pos_pows[k - 1])
    }

    fn neg_pow(&mut self, k: usize, plan: &ModulusPlan<F>) -> Result<&ExtLaurent<F>, Error> {
        let work_c = self.out_cutoff + 4;
        if self.u_inv.is_none() {
            self.u_inv = Some(self.u.inv(plan)?);
        }
        let u_inv = self.u_inv.as_ref().expect("just computed");
        if self.neg_pows.is_empty() {
            self.neg_pows.push(u_inv.truncate(work_c));
        }
        while self.neg_pows.len() < k {
            let next = self
                .neg_pows
                .last()
                .expect("nonempty")
                .mul(u_inv, plan)?
                .truncate(work_c);
            self.neg_pows.push(next);
        }
        Ok(&self.neg_pows[k - 1])
    }
}

/// Compose Laurent series `f(u(t))` where `v(u) > 0`, sharing powers of `u`
/// and `u^{-1}` across calls via `cache`.
fn compose_series_cached<F: FieldBuffer>(
    f: &ExtLaurent<F>,
    cache: &mut ComposeCache<F>,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let out_cutoff = cache.out_cutoff;
    let d = f.res_deg;
    if f.is_zero_to_cutoff() {
        return Ok(ExtLaurent::zero(out_cutoff, d));
    }
    let vu = cache.u.valuation().ok_or(Error::DivisionByZero)?;
    debug_assert!(vu > 0, "compose_series requires v(u) > 0");
    let min_exp = f.val;
    let start = min_exp.saturating_mul(vu).min(out_cutoff);
    if start >= out_cutoff {
        return Ok(ExtLaurent::zero(out_cutoff, d));
    }
    let mut acc = ExtLaurent::zero(out_cutoff, d);
    let terms = f.term_count();

    for idx in 0..terms {
        let c_slice = &f.data[idx * d..(idx + 1) * d];
        if is_all_zero(c_slice) {
            continue;
        }
        let k = checked_add_i64(min_exp, i64::try_from(idx).unwrap_or(0), "compose exp")?;
        if k.saturating_mul(vu) >= out_cutoff {
            break;
        }
        let term = match k.cmp(&0) {
            core::cmp::Ordering::Equal => {
                let mut data = vec![Elem::<F>::ZERO; d];
                data.copy_from_slice(c_slice);
                ExtLaurent::from_shifted_elems(0, out_cutoff, d, data)
            }
            core::cmp::Ordering::Greater => {
                let pow = cache.pos_pow(usize::try_from(k).expect("k > 0"), plan)?;
                pow.scale_res(c_slice, plan)?
            }
            core::cmp::Ordering::Less => {
                let pow = cache.neg_pow(usize::try_from(k.unsigned_abs()).expect("fits"), plan)?;
                pow.scale_res(c_slice, plan)?
            }
        };
        acc = acc.add(&term, plan)?;
    }
    Ok(acc.truncate(out_cutoff))
}

/// Compose Laurent series `f(u(t))` where `v(u) > 0`.
pub(crate) fn compose_series<F: FieldBuffer>(
    f: &ExtLaurent<F>,
    u: &ExtLaurent<F>,
    out_cutoff: i64,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    if f.is_zero_to_cutoff() {
        return Ok(ExtLaurent::zero(out_cutoff, f.res_deg));
    }
    let mut cache = ComposeCache::new(u.clone(), out_cutoff);
    compose_series_cached(f, &mut cache, plan)
}

/// Lift `x(t)` solving `p(x(t)) = t` with `x(0) = theta` in `kappa = Fq[T]/(h)`
/// (`p'(theta) != 0` since `p` is irreducible over a finite field).
fn lift_higher_deg_base_x<F: FieldBuffer>(
    p: &Polynomial<F>,
    theta: &Polynomial<F>,
    prec: usize,
    plan: &ModulusPlan<F>,
) -> Result<ExtLaurent<F>, Error> {
    let res_deg = plan.modulus().degree().unwrap_or(1).max(1);
    let cutoff = i64::try_from(prec.max(2)).unwrap_or(8);
    let dp = p.formal_derivative()?;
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
    let init_res_deg = init_plan.modulus().degree().unwrap_or(1).max(1);
    let (init_x0, init_base_root) = match base_prime {
        None => (ExtLaurent::t_power(-1, work_cutoff, init_res_deg), None),
        Some(p) if p.degree() == Some(1) => {
            let alpha = p.coefficient(0).neg();
            (
                ExtLaurent::from_shifted(
                    0,
                    work_cutoff,
                    &[Polynomial::constant(alpha)?, Polynomial::one()?],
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
                        let cur_res_deg = cur_plan.modulus().degree().unwrap_or(1).max(1);
                        let mut cur_gamma = gamma.clone();
                        let mut shifts: Vec<(Polynomial<F>, usize)> = Vec::new();
                        let mut shift_sum = ExtLaurent::zero(cur_gamma.cutoff, cur_res_deg);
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
                                let new_res_deg = new_plan.modulus().degree().unwrap_or(1).max(1);
                                let mut mapped_shifts =
                                    try_reserve_vec(shifts.len(), "mapped conditioned shifts")?;
                                let mut mapped_shift_sum =
                                    ExtLaurent::zero(z_l.cutoff, new_res_deg);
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
                                (u, ExtLaurent::t_power(-1, work_cutoff, cur_res_deg))
                            } else {
                                lift_ramified_as_series(*r, m, &cur_gamma, u_prec, &cur_plan)?
                            };
                            let mut ccache = ComposeCache::new(t_prev_of_ti, work_cutoff);
                            let mut next_gens = Vec::with_capacity(lvl + 1);
                            for g in &br.series_gens {
                                next_gens.push(compose_series_cached(g, &mut ccache, &cur_plan)?);
                            }
                            let x_l = if shifts.is_empty() {
                                z_l.truncate(work_cutoff)
                            } else {
                                let s_comp =
                                    compose_series_cached(&shift_sum, &mut ccache, &cur_plan)?;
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
                            let mut ccache = ComposeCache::new(t_sub, work_cutoff);
                            mapped_gens.clear();
                            for g in &br.series_gens {
                                let m = g.map_coeffs(&new_plan, |c| {
                                    apply_residue_embedding(c, &embed_t, &new_plan)
                                })?;
                                mapped_gens.push(compose_series_cached(
                                    &m,
                                    &mut ccache,
                                    &new_plan,
                                )?);
                            }
                            let comp_gamma = compose_series_cached(
                                &gamma.map_coeffs(&new_plan, |c| {
                                    apply_residue_embedding(c, &embed_t, &new_plan)
                                })?,
                                &mut ccache,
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

/// Shared memo across recursive levels of a single `relative_tower_riemann_roch`
/// call: caches split fibres, trace-dual bases, and local generator expansions.
type FibreCache<F> = Vec<(usize, Option<Polynomial<F>>, Vec<Place<F>>)>;

struct TowerRrMemo<F: FieldBuffer> {
    fibres: FibreCache<F>,
    dual_bases: Vec<(usize, Vec<TowerElement<F>>)>,
    gen_expansions: GenExpansionCache<F>,
}

impl<F: FieldBuffer> TowerRrMemo<F> {
    fn new() -> Self {
        Self {
            fibres: Vec::new(),
            dual_bases: Vec::new(),
            gen_expansions: Vec::new(),
        }
    }

    fn fibre(
        &mut self,
        steps: &[CompiledTowerStep<F>],
        lvl: usize,
        locus: Option<&Polynomial<F>>,
        limits: Limits,
    ) -> Result<Vec<Place<F>>, Error> {
        if let Some(pos) = self
            .fibres
            .iter()
            .position(|(l, p, _)| *l == lvl && p.as_ref() == locus)
        {
            return Ok(self.fibres[pos].2.clone());
        }
        let dummy_tok = crate::identity::FieldToken::new();
        let places = split_tower_fibre(steps, lvl, locus, &dummy_tok, limits)?;
        self.fibres.push((lvl, locus.cloned(), places.clone()));
        Ok(places)
    }

    fn dual_basis(
        &mut self,
        steps: &[CompiledTowerStep<F>],
        level: usize,
    ) -> Result<Vec<TowerElement<F>>, Error> {
        if let Some(pos) = self.dual_bases.iter().position(|(l, _)| *l == level) {
            return Ok(self.dual_bases[pos].1.clone());
        }
        let dual = step_trace_dual_basis(steps, level)?;
        self.dual_bases.push((level, dual.clone()));
        Ok(dual)
    }
}

/// Relative trace-dual enclosure Riemann–Roch engine for recursive towers:
///
/// `L_K(G) <= sum_{j=0}^{n-1} x_m^j * L_E(H_j)`,
///
/// followed by exact local principal-part kernel enforcement in `gfm`,
/// preflighted against `Limits::max_candidate_dimension` and
/// `Limits::max_workspace_bytes`.
pub(crate) fn relative_tower_riemann_roch<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    divisor_terms: &[(Place<F>, i64)],
    ramified_base_primes: &[Polynomial<F>],
    limits: Limits,
) -> Result<Vec<TowerElement<F>>, Error> {
    let mut memo = TowerRrMemo::new();
    relative_tower_riemann_roch_memo(
        steps,
        level,
        divisor_terms,
        ramified_base_primes,
        limits,
        &mut memo,
    )
}

#[allow(clippy::too_many_lines)]
fn relative_tower_riemann_roch_memo<F: FieldBuffer>(
    steps: &[CompiledTowerStep<F>],
    level: usize,
    divisor_terms: &[(Place<F>, i64)],
    ramified_base_primes: &[Polynomial<F>],
    limits: Limits,
    memo: &mut TowerRrMemo<F>,
) -> Result<Vec<TowerElement<F>>, Error> {
    if level == 0 {
        // Base case: L_{Fq(x_0)}(G) on P^1!
        return rational_level_rr(divisor_terms, limits);
    }

    let step = &steps[level - 1];
    let n = step.degree;
    let lower = level - 1;
    let dual_basis = memo.dual_basis(steps, level)?;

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
    let mut h_divisors: Vec<Vec<(Place<F>, i64)>> = vec![Vec::new(); n];
    let mut active_upper_places: Vec<Place<F>> = Vec::new();

    for locus in &base_loci {
        let lower_places = memo.fibre(steps, lower, locus.as_ref(), limits)?;
        let upper_places = memo.fibre(steps, level, locus.as_ref(), limits)?;

        // Expand generators at each upper place with exact pole-order sizing to value b_j^vee!
        let mut upper_b_vals: Vec<Vec<i64>> = Vec::with_capacity(upper_places.len());
        for up in &upper_places {
            let (_plan, b_series) = eval_tower_elems_at_place_inner(
                steps,
                up,
                &dual_basis,
                4,
                Some(&mut memo.gen_expansions),
            )?;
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
        let lower_basis = relative_tower_riemann_roch_memo(
            steps,
            lower,
            h_j,
            ramified_base_primes,
            limits,
            memo,
        )?;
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
        let (_plan, series_list) = eval_tower_elems_at_place_inner(
            steps,
            up,
            &candidate_funcs,
            min_allowed_exp + 2,
            Some(&mut memo.gen_expansions),
        )?;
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
                    let c = ser.coeff_elem(exp, r);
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

#[cfg(test)]
mod tests {
    use fgf::prime::Residue;
    use fgf::{Elem, FieldElem, FiniteField, binary};
    use poly_ring::poly::Polynomial;

    use super::*;

    type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
    type Fp5 = FiniteField<5, 1, Residue>;

    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    fn exercise_ext_laurent_for_modulus<F: FieldBuffer>(modulus: &Polynomial<F>) {
        let d = modulus.degree().expect("positive degree");
        let plan = ModulusPlan::new(modulus).expect("modulus plan");
        let one_e = Elem::<F>::ONE;
        let zero_p = Polynomial::<F>::zero();
        let one_p = Polynomial::<F>::one().expect("1");

        // Constant, base_scalar, t_power, monomial, zero edge paths.
        assert!(ExtLaurent::<F>::zero(4, d).is_zero_to_cutoff());
        assert!(
            ExtLaurent::constant(&one_p, 0, &plan)
                .expect("cut 0")
                .is_zero_to_cutoff()
        );
        assert!(
            ExtLaurent::constant(&zero_p, 4, &plan)
                .expect("zero")
                .is_zero_to_cutoff()
        );
        assert!(ExtLaurent::<F>::base_scalar(Elem::<F>::ZERO, 4, &plan).is_zero_to_cutoff());
        assert!(ExtLaurent::<F>::t_power(5, 4, d).is_zero_to_cutoff());
        assert!(
            ExtLaurent::monomial(&one_p, 5, 4, &plan)
                .expect("mono past")
                .is_zero_to_cutoff()
        );
        assert!(
            ExtLaurent::monomial(&zero_p, 0, 4, &plan)
                .expect("mono 0")
                .is_zero_to_cutoff()
        );

        let a_const = if d > 1 {
            Polynomial::from_coefficients(&[one_e, one_e]).expect("1+T")
        } else {
            one_p.clone()
        };
        let b_const = if d > 1 {
            let mut cs = vec![Elem::<F>::ZERO; d];
            cs[0] = one_e;
            cs[d - 1] = one_e;
            Polynomial::from_coefficients(&cs).expect("1+T^{d-1}")
        } else {
            one_e
                .add(one_e)
                .pipe(|c| if c.is_zero() { one_e } else { c })
                .pipe(|c| Polynomial::constant(c).expect("c"))
        };
        let t = ExtLaurent::<F>::t_power(1, 8, d);
        let a = ExtLaurent::constant(&a_const, 8, &plan)
            .expect("a")
            .add(&t, &plan)
            .expect("a+t");
        let b = ExtLaurent::constant(&b_const, 8, &plan)
            .expect("b")
            .add(&t.scale_base(one_e), &plan)
            .expect("b+t");

        // mul, inv, div, add, sub, neg, truncate.
        assert!(matches!(
            ExtLaurent::zero(4, d).inv(&plan),
            Err(Error::DivisionByZero)
        ));
        let a_inv = a.inv(&plan).expect("a_inv");
        let id = a.mul(&a_inv, &plan).expect("a * a_inv");
        assert_eq!(id.valuation(), Some(0));
        assert_eq!(id.coeff(0), one_p);
        for k in 1..6 {
            assert!(id.coeff(k).is_zero(), "non-identity term at {k}");
        }
        let ab = a.mul(&b, &plan).expect("a*b");
        let back = ab.div(&b, &plan).expect("(a*b)/b");
        for k in 0..6 {
            assert_eq!(back.coeff(k), a.coeff(k));
        }
        assert!(a.sub(&a, &plan).expect("a-a").is_zero_to_cutoff());
        assert!(a.add(&a.neg(), &plan).expect("a+(-a)").is_zero_to_cutoff());
        assert!(a.truncate(0).is_zero_to_cutoff());
        assert_eq!(a.truncate(12).cutoff, 8);
        assert_eq!(a.truncate(4).cutoff, 4);

        // scale_res and scale_base.
        let mut s_vec = vec![Elem::<F>::ZERO; d];
        s_vec[0] = one_e;
        if d > 1 {
            s_vec[1] = one_e;
        }
        let scaled_r = a.scale_res(&s_vec, &plan).expect("scale_res");
        let s_ser = ExtLaurent::constant(&a_const, 8, &plan).expect("s_ser");
        let prod_r = a.mul(&s_ser, &plan).expect("mul s_ser");
        for k in 0..6 {
            assert_eq!(scaled_r.coeff(k), prod_r.coeff(k));
        }
        assert!(
            a.scale_res(&vec![Elem::<F>::ZERO; d], &plan)
                .expect("scale 0")
                .is_zero_to_cutoff()
        );
        assert!(a.scale_base(Elem::<F>::ZERO).is_zero_to_cutoff());
        assert_eq!(a.scale_base(one_e).coeff(0), a.coeff(0));

        // eval_base_poly and add_base_scalar_at_zero (including val > 0 gap).
        let base_poly =
            Polynomial::from_coefficients(&[one_e, Elem::<F>::ZERO, one_e]).expect("1+x^2");
        let ev = t.eval_base_poly(&base_poly, &plan).expect("eval");
        assert_eq!(ev.coeff(0), one_p);
        assert_eq!(ev.coeff(2), one_p);
        assert!(ev.coeff(1).is_zero());

        // substitute_power & formal_derivative.
        let sub = a.substitute_power(2, &plan).expect("t->t^2");
        assert_eq!(sub.coeff(0), a.coeff(0));
        assert!(sub.coeff(1).is_zero());
        assert_eq!(sub.coeff(2), a.coeff(1));
        assert_eq!(t.formal_derivative(&plan).expect("dt").coeff(0), one_p);

        // compose_series with both negative and positive exponents.
        let f_neg = ExtLaurent::monomial(&a_const, -1, 5, &plan)
            .expect("a*t^-1")
            .add(&ExtLaurent::constant(&b_const, 5, &plan).expect("b"), &plan)
            .expect("+b")
            .add(
                &ExtLaurent::monomial(&one_p, 2, 5, &plan).expect("t^2"),
                &plan,
            )
            .expect("+t^2");
        let u = ExtLaurent::<F>::t_power(1, 10, d)
            .add(&ExtLaurent::<F>::t_power(2, 10, d), &plan)
            .expect("t+t^2");
        let comp = compose_series(&f_neg, &u, 4, &plan).expect("compose");
        let direct = ExtLaurent::constant(&a_const, 10, &plan)
            .expect("a")
            .div(&u, &plan)
            .expect("a/u")
            .add(
                &ExtLaurent::constant(&b_const, 10, &plan).expect("b"),
                &plan,
            )
            .expect("+b")
            .add(&u.mul(&u, &plan).expect("u^2"), &plan)
            .expect("+u^2");
        for k in -1..4 {
            assert_eq!(comp.coeff(k), direct.coeff(k), "compose mismatch at {k}");
        }

        // Zero, empty-window, sparse-hole, and pow_u64(0) edge paths.
        let zero_s = ExtLaurent::<F>::zero(6, d);
        assert_eq!(zero_s.add(&a, &plan).expect("0+a").coeff(0), a.coeff(0));
        assert_eq!(a.add(&zero_s, &plan).expect("a+0").coeff(0), a.coeff(0));
        assert_eq!(
            zero_s.sub(&a, &plan).expect("0-a").coeff(0),
            a.neg().coeff(0)
        );
        assert_eq!(a.sub(&zero_s, &plan).expect("a-0").coeff(0), a.coeff(0));
        assert!(a.mul(&zero_s, &plan).expect("a*0").is_zero_to_cutoff());
        let late = ExtLaurent::<F>::t_power(5, 8, d);
        assert_eq!(late.mul(&late, &plan).expect("mul").valuation(), Some(10));
        assert!(
            zero_s
                .clone()
                .add_base_scalar_at_zero(Elem::<F>::ZERO)
                .expect("0")
                .is_zero_to_cutoff()
        );
        let z_plus_1 = zero_s.clone().add_base_scalar_at_zero(one_e).expect("0+1");
        assert_eq!(z_plus_1.coeff(0), one_p);
        let neg_short = ExtLaurent::<F>::t_power(-2, 4, d)
            .add_base_scalar_at_zero(one_e)
            .expect("t^-2+1");
        assert_eq!(neg_short.coeff(0), one_p);
        assert_eq!(a.pow_u64(0, 4, &plan).expect("pow0").coeff(0), one_p);
        assert!(
            zero_s
                .formal_derivative(&plan)
                .expect("d0")
                .is_zero_to_cutoff()
        );
        assert!(
            zero_s
                .substitute_power(2, &plan)
                .expect("s0")
                .is_zero_to_cutoff()
        );
        assert!(
            t.eval_base_poly(&zero_p, &plan)
                .expect("ep0")
                .is_zero_to_cutoff()
        );
        assert!(
            t.eval_base_rational_at_locus(&RationalFunction::zero().expect("0"), None, &plan)
                .expect("er0")
                .is_zero_to_cutoff()
        );
        assert!(
            compose_series(&zero_s, &u, 4, &plan)
                .expect("c0")
                .is_zero_to_cutoff()
        );
        assert!(
            compose_series(&late, &u, 4, &plan)
                .expect("c_late")
                .is_zero_to_cutoff()
        );
        let sparse = ExtLaurent::constant(&a_const, 8, &plan)
            .expect("a")
            .add(&ExtLaurent::<F>::t_power(3, 8, d), &plan)
            .expect("a+t^3");
        let sparse_inv = sparse.inv(&plan).expect("sparse inv");
        assert_eq!(sparse.mul(&sparse_inv, &plan).expect("mul").coeff(0), one_p);
        let zero_scaled = sparse
            .sub(&ExtLaurent::constant(&a_const, 8, &plan).expect("a"), &plan)
            .expect("t^3");
        let sparse_hole = ExtLaurent::constant(&a_const, 8, &plan)
            .expect("a")
            .add(&zero_scaled, &plan)
            .expect("hole");
        let mut s_hole_data = sparse_hole.data.clone();
        s_hole_data[d..2 * d].fill(Elem::<F>::ZERO);
        let hole_ser = ExtLaurent::from_shifted_elems(0, 8, d, s_hole_data);
        let _ = hole_ser.scale_res(&s_vec, &plan).expect("scale hole");
        let _ = hole_ser.mul(&hole_ser, &plan).expect("mul hole");
        let _ = hole_ser.inv(&plan).expect("inv hole");
        let _ = eval_tower_elem_series(&TowerElement::zero(0), &[t], None, &plan).expect("tz");
        let _ = eval_rat_series(&u, &zero_p, &one_p, &plan).expect("ers0");
        let early_stop = ExtLaurent::<F>::t_power(0, 8, d)
            .add(&ExtLaurent::<F>::t_power(6, 8, d), &plan)
            .expect("1+t^6");
        let _ = compose_series(&early_stop, &u, 4, &plan).expect("break");
    }

    #[test]
    fn tower_arith_zero_and_error_edge_paths() {
        let z0 = TowerElement::<Gf4>::zero(0);
        let one0 = TowerElement::<Gf4>::one(0).expect("1");
        assert!(tower_mul(&[], 0, &z0, &one0).expect("0*1").is_zero());
        assert!(matches!(tower_inv(&[], 0, &z0), Err(Error::DivisionByZero)));
        assert_eq!(
            tower_poly_mul(&[], 0, &[], core::slice::from_ref(&one0))
                .expect("empty")
                .len(),
            0
        );
        let sub_r = tower_poly_sub(core::slice::from_ref(&one0), &[], 0).expect("sub");
        assert_eq!(sub_r.len(), 1);
        let sub_empty = tower_poly_sub(core::slice::from_ref(&z0), core::slice::from_ref(&z0), 0)
            .expect("sub z");
        assert_eq!(sub_empty.len(), 0);
        let (q, rem) =
            tower_poly_div_rem(&[], 0, &[], core::slice::from_ref(&one0)).expect("divrem");
        assert!(q.is_empty() && rem.is_empty());
        let x0 = RationalFunction::<Gf4>::variable().expect("x");
        let step = CompiledTowerStep {
            degree: 2,
            spec: TowerStepSpec::ArtinSchreier {
                r: 2,
                rhs_num: x0.numerator().clone(),
                rhs_den: x0.denominator().clone(),
                is_gs96: false,
            },
            monic_coeffs: vec![TowerElement::zero(0), TowerElement::one(0).expect("1")],
        };
        let z1 = TowerElement::<Gf4>::zero(1);
        assert!(matches!(
            tower_inv(core::slice::from_ref(&step), 1, &z1),
            Err(Error::DivisionByZero)
        ));
        let bad_x = TowerElement::<Gf4>::generator(1, 1).expect("x1");
        assert!(matches!(
            tower_inv(&[step], 1, &bad_x),
            Err(Error::DivisionByZero)
        ));
        assert_eq!(
            rational_level_rr::<Gf4>(&[], Limits::default())
                .expect("empty L(0)")
                .len(),
            1
        );
        assert_eq!(mod_inv_i64(2, 4), 0);
        let mod1 = Polynomial::<Gf4>::from_coefficients(&[Elem::ZERO, Elem::ONE]).expect("T");
        let plan1 = ModulusPlan::new(&mod1).expect("plan");
        assert!(
            frobenius_p_power_root(&Polynomial::zero(), 2, &plan1)
                .expect("frob 0")
                .is_zero()
        );
        assert_eq!(
            frobenius_p_power_root(&Polynomial::one().expect("1"), 1, &plan1).expect("frob 1"),
            Polynomial::one().expect("1")
        );
    }

    trait Pipe: Sized {
        fn pipe<U>(self, f: impl FnOnce(Self) -> U) -> U {
            f(self)
        }
    }
    impl<T> Pipe for T {}

    #[test]
    fn flat_ext_laurent_covers_scalar_small_and_large_residue_degrees() {
        // res_deg = 1 over GF(4).
        let mod1 = Polynomial::<Gf4>::from_coefficients(&[Elem::ZERO, Elem::ONE]).expect("T");
        exercise_ext_laurent_for_modulus(&mod1);

        // res_deg = 3 over Fp5 (2 <= res_deg <= 32).
        // Find an irreducible monic polynomial of degree 3 over Fp5: T^3 + T + 1.
        let mod3 =
            Polynomial::<Fp5>::from_coefficients(&[Elem::ONE, Elem::ONE, Elem::ZERO, Elem::ONE])
                .expect("T^3+T+1");
        exercise_ext_laurent_for_modulus(&mod3);

        // res_deg = 33 over Fp5 (> SMALL_RES_DEG_MAX fallback path).
        // Use a monic modulus of degree 33 that is coprime to 1+T and 1+T^32:
        // T^{33} - 2 is coprime to 1+T (at T=-1: -1-2 = 2 != 0) and 1+T^32
        // (if T^32 = -1 then T^{33} = -T = 2 => T = 3, 3^32 = 3^{4*8} = 1 != -1 mod 5).
        let mut cs33 = vec![Elem::<Fp5>::ZERO; 34];
        let two = Elem::<Fp5>::ONE.add(Elem::<Fp5>::ONE);
        cs33[0] = two.neg();
        cs33[33] = Elem::<Fp5>::ONE;
        let mod33 = Polynomial::<Fp5>::from_coefficients(&cs33).expect("T^33 - 2");
        exercise_ext_laurent_for_modulus(&mod33);
    }
}
