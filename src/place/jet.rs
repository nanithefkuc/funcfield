//! Local uniformizing parameters (`LocalParameter<F>`), half-open rational
//! Laurent jets (`LaurentJet<F>`), and reusable expansion workspaces
//! (`ExpansionWorkspace<F>`) with a warmed zero-allocation Newton path (`A4`).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::jet::{JetPlan, JetScratch};
use poly_ring::poly::Polynomial;

use crate::error::Error;
use crate::geometry::{checked_add_i64, checked_mul, try_reserve_vec};
use crate::identity::{FieldToken, ParamToken, assert_same_param};
use crate::order::MonicEquation;
use crate::place::key::PlaceKey;
use crate::place::place::RationalPlace;

#[derive(Debug)]
pub(crate) struct LocalParamInner<F: FieldBuffer> {
    pub(crate) field_token: FieldToken,
    pub(crate) param_token: ParamToken,
    pub(crate) place: RationalPlace<F>,
    pub(crate) is_canonical: bool,
    /// Optional custom uniformizer stored as ambient representation (only set
    /// when `is_canonical == false`).
    pub(crate) custom_uniformizer: Option<Vec<crate::function::rational::RationalFunction<F>>>,
}

/// A local uniformizing parameter `t_P` (`v_P(t_P) = 1`) at a rational place
/// `P`, carrying field and parameter provenance.
#[derive(Clone)]
pub struct LocalParameter<F: FieldBuffer> {
    pub(crate) inner: Arc<LocalParamInner<F>>,
}

impl<F: FieldBuffer> fmt::Debug for LocalParameter<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalParameter")
            .field("place", &self.inner.place)
            .field("is_canonical", &self.inner.is_canonical)
            .finish()
    }
}

impl<F: FieldBuffer> PartialEq for LocalParameter<F> {
    fn eq(&self, other: &Self) -> bool {
        if self.inner.place != other.inner.place {
            return false;
        }
        if self.inner.is_canonical && other.inner.is_canonical {
            return true;
        }
        self.inner.param_token.same(&other.inner.param_token)
    }
}

impl<F: FieldBuffer> Eq for LocalParameter<F> {}

impl<F: FieldBuffer> LocalParameter<F> {
    pub(crate) fn canonical(place: RationalPlace<F>) -> Self {
        let field_token = place.as_place().field_token().clone();
        Self {
            inner: Arc::new(LocalParamInner {
                field_token,
                param_token: ParamToken::new(),
                place,
                is_canonical: true,
                custom_uniformizer: None,
            }),
        }
    }

    pub(crate) fn custom(
        place: RationalPlace<F>,
        ambient: Vec<crate::function::rational::RationalFunction<F>>,
    ) -> Self {
        let field_token = place.as_place().field_token().clone();
        Self {
            inner: Arc::new(LocalParamInner {
                field_token,
                param_token: ParamToken::new(),
                place,
                is_canonical: false,
                custom_uniformizer: Some(ambient),
            }),
        }
    }

    pub(crate) fn field_token(&self) -> &FieldToken {
        &self.inner.field_token
    }

    pub(crate) fn param_token(&self) -> &ParamToken {
        &self.inner.param_token
    }

    pub(crate) fn is_compatible(&self, other: &Self) -> bool {
        self == other
    }

    /// The rational place at which this uniformizer is centered.
    #[must_use]
    pub fn place(&self) -> &RationalPlace<F> {
        &self.inner.place
    }

    /// Whether this parameter is the presentation's canonical uniformizer at `P`.
    #[must_use]
    pub fn is_canonical(&self) -> bool {
        self.inner.is_canonical
    }
}

/// Truncated local Laurent expansion over a half-open exponent window
/// `[start, cutoff)`:
///
/// `f = sum_{j = start}^{cutoff - 1} c_j * t_P^j + O(t_P^cutoff)`.
///
/// Preserves the exact precision boundary `cutoff` even when trailing
/// coefficients vanish. An empty window (`start == cutoff`) or all-zero
/// `coeffs` is a normal valid result when a function vanishes through `cutoff`.
#[derive(Clone, Debug)]
pub struct LaurentJet<F: FieldBuffer> {
    param: LocalParameter<F>,
    start: i64,
    cutoff: i64,
    /// `coeffs.coefficient(k)` is the coefficient of `t_P^{start + k}` for
    /// `0 <= k < (cutoff - start)`.
    coeffs: Polynomial<F>,
}

impl<F: FieldBuffer> PartialEq for LaurentJet<F> {
    fn eq(&self, other: &Self) -> bool {
        if self.param != other.param || self.cutoff != other.cutoff {
            return false;
        }
        // Two jets with the same parameter and cutoff are equal iff every
        // coefficient below `cutoff` agrees (allowing normalized start shifts
        // when leading terms are zero).
        let min_s = self.start.min(other.start);
        for e in min_s..self.cutoff {
            if self.coefficient(e) != other.coefficient(e) {
                return false;
            }
        }
        true
    }
}

impl<F: FieldBuffer> Eq for LaurentJet<F> {}

impl<F: FieldBuffer> LaurentJet<F> {
    /// Construct a Laurent jet on `[start, cutoff)` from shifted polynomial
    /// `coeffs`.
    ///
    /// # Panics
    ///
    /// Panics if `cutoff < start` (`E3`).
    #[track_caller]
    pub(crate) fn new(
        param: LocalParameter<F>,
        start: i64,
        cutoff: i64,
        mut coeffs: Polynomial<F>,
    ) -> Self {
        assert!(
            cutoff >= start,
            "LaurentJet::new: malformed precision interval cutoff ({cutoff}) < start ({start})"
        );
        let span = usize::try_from(cutoff - start).unwrap_or(usize::MAX);
        coeffs.truncate(span);
        Self {
            param,
            start,
            cutoff,
            coeffs,
        }
    }

    /// Construct an empty zero jet `0 + O(t_P^cutoff)` reusable as an output
    /// buffer for `expand_into`.
    ///
    /// # Panics
    ///
    /// Panics if `cutoff < start` (`E3`).
    #[must_use]
    #[track_caller]
    pub fn zero(param: LocalParameter<F>, start: i64, cutoff: i64) -> Self {
        Self::new(param, start, cutoff, Polynomial::zero())
    }

    /// Rewrite this jet in-place from a packed coefficient slice without
    /// reallocating `self.coeffs` when its capacity suffices (`A4`).
    pub(crate) fn assign_from_packed(
        &mut self,
        param: &LocalParameter<F>,
        start: i64,
        cutoff: i64,
        packed: &[u8],
    ) -> Result<(), Error> {
        debug_assert!(cutoff >= start);
        if self.param != *param {
            self.param = param.clone();
        }
        self.start = start;
        self.cutoff = cutoff;
        self.coeffs.assign_packed(packed)?;
        Ok(())
    }

    /// Rational place at which this jet is expanded.
    #[must_use]
    pub fn place(&self) -> &RationalPlace<F> {
        self.param.place()
    }

    /// Local uniformizing parameter `t_P`.
    #[must_use]
    pub const fn parameter(&self) -> &LocalParameter<F> {
        &self.param
    }

    /// Inclusive starting exponent `start`.
    #[must_use]
    pub const fn start(&self) -> i64 {
        self.start
    }

    /// Exclusive precision cutoff exponent `cutoff` (`O(t_P^cutoff)`).
    #[must_use]
    pub const fn cutoff(&self) -> i64 {
        self.cutoff
    }

    /// Number of exponent positions in `[start, cutoff)`.
    #[must_use]
    pub fn precision(&self) -> usize {
        usize::try_from(self.cutoff - self.start).unwrap_or(0)
    }

    /// Whether every coefficient below `cutoff` is zero.
    #[must_use]
    pub fn is_zero_to_cutoff(&self) -> bool {
        self.coeffs.is_zero()
    }

    /// Shifted polynomial `sum_{k >= 0} c_{start + k} T^k`.
    #[must_use]
    pub const fn as_polynomial(&self) -> &Polynomial<F> {
        &self.coeffs
    }

    /// Coefficient of `t_P^exp`, returning `None` if `exp >= cutoff` (unknown
    /// beyond truncation), `Some(ZERO)` if `exp < start`, and the stored
    /// coefficient when `start <= exp < cutoff`.
    #[must_use]
    pub fn coefficient(&self, exp: i64) -> Option<Elem<F>> {
        if exp >= self.cutoff {
            return None;
        }
        if exp < self.start {
            return Some(Elem::<F>::ZERO);
        }
        let idx = usize::try_from(exp - self.start).ok()?;
        Some(self.coeffs.coefficient(idx))
    }

    /// Lowest exponent with a nonzero coefficient below `cutoff`, or `None` if
    /// the jet vanishes through `cutoff`.
    #[must_use]
    pub fn valuation(&self) -> Option<i64> {
        if self.coeffs.is_zero() {
            return None;
        }
        let count = self.coeffs.coefficient_count();
        for k in 0..count {
            if !self.coeffs.coefficient(k).is_zero() {
                return self.start.checked_add(i64::try_from(k).ok()?);
            }
        }
        None
    }

    /// Local residue `[t_P^{-1}]` if `-1 < cutoff`, else `None`.
    #[must_use]
    pub fn residue(&self) -> Option<Elem<F>> {
        self.coefficient(-1)
    }

    /// Truncate this jet to a smaller cutoff `new_cutoff <= self.cutoff`.
    ///
    /// # Panics
    ///
    /// Panics if `new_cutoff > self.cutoff` (`E3`).
    #[must_use]
    #[track_caller]
    pub fn truncate(&self, new_cutoff: i64) -> Self {
        assert!(
            new_cutoff <= self.cutoff,
            "LaurentJet::truncate: new_cutoff ({new_cutoff}) exceeds current cutoff ({})",
            self.cutoff
        );
        let new_start = self.start.min(new_cutoff);
        let span = usize::try_from(new_cutoff - new_start).unwrap_or(0);
        let mut coeffs = self.coeffs.clone();
        coeffs.truncate(span);
        Self {
            param: self.param.clone(),
            start: new_start,
            cutoff: new_cutoff,
            coeffs,
        }
    }

    /// Add two jets sharing the same local parameter, truncating to
    /// `min(self.cutoff, rhs.cutoff)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`] on
    /// resource failure.
    ///
    /// # Panics
    ///
    /// Panics if the two jets use different local parameters (`E3`).
    #[track_caller]
    pub fn add(&self, rhs: &Self) -> Result<Self, Error> {
        assert_compatible_param("LaurentJet::add", &self.param, &rhs.param);
        let cutoff = self.cutoff.min(rhs.cutoff);
        let start = self.start.min(rhs.start).min(cutoff);
        let span = crate::geometry::to_usize_checked(cutoff - start, "LaurentJet::add span")?;
        let mut out = vec![Elem::<F>::ZERO; span];
        for (k, slot) in out.iter_mut().enumerate() {
            let exp = checked_add_i64(start, i64::try_from(k).unwrap_or(0), "jet exponent")?;
            let a = self.coefficient(exp).unwrap_or(Elem::<F>::ZERO);
            let b = rhs.coefficient(exp).unwrap_or(Elem::<F>::ZERO);
            *slot = a.add(b);
        }
        Ok(Self::new(
            self.param.clone(),
            start,
            cutoff,
            Polynomial::from_coefficients(&out)?,
        ))
    }

    /// Subtract two jets sharing the same local parameter.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if the two jets use different local parameters (`E3`).
    #[track_caller]
    pub fn sub(&self, rhs: &Self) -> Result<Self, Error> {
        assert_compatible_param("LaurentJet::sub", &self.param, &rhs.param);
        self.add(&rhs.neg())
    }

    /// Negate this jet.
    #[must_use]
    pub fn neg(&self) -> Self {
        Self {
            param: self.param.clone(),
            start: self.start,
            cutoff: self.cutoff,
            coeffs: self.coeffs.negated(),
        }
    }

    /// Scale this jet by `c in Fq`.
    #[must_use]
    pub fn scale(&self, c: Elem<F>) -> Self {
        Self {
            param: self.param.clone(),
            start: self.start,
            cutoff: self.cutoff,
            coeffs: self.coeffs.scaled(c),
        }
    }

    /// Multiply two jets sharing the same local parameter, propagating exact
    /// precision `min(v(a) + cutoff(b), v(b) + cutoff(a))`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if the two jets use different local parameters (`E3`).
    #[track_caller]
    pub fn mul(&self, rhs: &Self) -> Result<Self, Error> {
        assert_compatible_param("LaurentJet::mul", &self.param, &rhs.param);
        let va = self.valuation().unwrap_or(self.cutoff);
        let vb = rhs.valuation().unwrap_or(rhs.cutoff);
        let c1 = checked_add_i64(va, rhs.cutoff, "jet mul cutoff")?;
        let c2 = checked_add_i64(vb, self.cutoff, "jet mul cutoff")?;
        let cutoff = c1.min(c2);
        let start = checked_add_i64(va, vb, "jet mul start")?.min(cutoff);
        let span = crate::geometry::to_usize_checked(cutoff - start, "LaurentJet::mul span")?;
        if span == 0 || self.is_zero_to_cutoff() || rhs.is_zero_to_cutoff() {
            return Ok(Self::zero(self.param.clone(), start, cutoff));
        }
        let mut out = vec![Elem::<F>::ZERO; span];
        for i in 0..span {
            let ea = checked_add_i64(va, i64::try_from(i).unwrap_or(0), "jet mul exp")?;
            let ca = self.coefficient(ea).unwrap_or(Elem::<F>::ZERO);
            if ca.is_zero() {
                continue;
            }
            for j in 0..(span - i) {
                let eb = checked_add_i64(vb, i64::try_from(j).unwrap_or(0), "jet mul exp")?;
                let cb = rhs.coefficient(eb).unwrap_or(Elem::<F>::ZERO);
                if !cb.is_zero() {
                    out[i + j] = out[i + j].add(ca.mul(cb));
                }
            }
        }
        Ok(Self::new(
            self.param.clone(),
            start,
            cutoff,
            Polynomial::from_coefficients(&out)?,
        ))
    }

    /// Formal derivative `d/dt_P` in characteristic `p`, shifting cutoff to
    /// `cutoff - 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn formal_derivative(&self) -> Result<Self, Error> {
        let new_cutoff = self.cutoff.checked_sub(1).ok_or(Error::GeometryOverflow {
            resource: "jet derivative cutoff",
        })?;
        let new_start = self.start.checked_sub(1).ok_or(Error::GeometryOverflow {
            resource: "jet derivative start",
        })?;
        let span =
            crate::geometry::to_usize_checked(new_cutoff - new_start, "jet derivative span")?;
        let mut out = vec![Elem::<F>::ZERO; span];
        for (k, slot) in out.iter_mut().enumerate() {
            let exp = checked_add_i64(self.start, i64::try_from(k).unwrap_or(0), "jet deriv exp")?;
            let factor = crate::geometry::elem_from_i64::<F>(exp);
            if !factor.is_zero() {
                *slot = self.coeffs.coefficient(k).mul(factor);
            }
        }
        Ok(Self::new(
            self.param.clone(),
            new_start,
            new_cutoff,
            Polynomial::from_coefficients(&out)?,
        ))
    }
}

#[track_caller]
fn assert_compatible_param<F: FieldBuffer>(op: &str, a: &LocalParameter<F>, b: &LocalParameter<F>) {
    if !a.is_compatible(b) {
        assert_same_param(op, a.param_token(), b.param_token());
        panic!("{op}: Laurent jets use different local parameters");
    }
}

/// Cached warmed Newton lifting plan and scratch slices for zero-allocation
/// expansions at an unramified rational place `P = (alpha, beta)` (`A4`).
pub(crate) struct NewtonCache<F: FieldBuffer> {
    pub(crate) field_token: FieldToken,
    pub(crate) place_key: PlaceKey,
    pub(crate) precision: usize,
    pub(crate) max_poly_coeffs: usize,
    pub(crate) jet_plan: JetPlan<F>,
    pub(crate) jet_scratch: JetScratch<F>,
    /// Pre-lifted powers `1, y(alpha + T), ..., y(alpha + T)^{n - 1} mod T^{precision}`
    /// in user presentation generator `y` (not rescaled `Y`).
    pub(crate) y_powers: Vec<Vec<Elem<F>>>,
}

/// Reusable workspace for local Laurent expansions (`Function::expand_into`,
/// `LocalJetMap::jets_into`).
///
/// Once warmed for a rational unramified place and precision bound, repeated
/// expansions of functions with bounded `x`-degree execute with zero heap
/// allocations (`A4`).
pub struct ExpansionWorkspace<F: FieldBuffer> {
    pub(crate) newton_cache: Option<NewtonCache<F>>,
    /// Reusable scalar buffers for zero-alloc series evaluation & inversion.
    pub(crate) poly_buf: Vec<Elem<F>>,
    pub(crate) trans_buf: Vec<Elem<F>>,
    pub(crate) num_buf: Vec<Elem<F>>,
    pub(crate) den_buf: Vec<Elem<F>>,
    pub(crate) inv_buf: Vec<Elem<F>>,
    pub(crate) out_buf: Vec<Elem<F>>,
    pub(crate) packed_out: Vec<u8>,
}

impl<F: FieldBuffer> fmt::Debug for ExpansionWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpansionWorkspace")
            .field("has_newton_cache", &self.newton_cache.is_some())
            .field("retained_bytes", &self.retained_bytes())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Default for ExpansionWorkspace<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: FieldBuffer> ExpansionWorkspace<F> {
    /// Create an empty reusable expansion workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            newton_cache: None,
            poly_buf: Vec::new(),
            trans_buf: Vec::new(),
            num_buf: Vec::new(),
            den_buf: Vec::new(),
            inv_buf: Vec::new(),
            out_buf: Vec::new(),
            packed_out: Vec::new(),
        }
    }

    /// Approximate heap capacity currently retained by this workspace in bytes.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        let elem_sz = core::mem::size_of::<Elem<F>>();
        let buf_bytes = (self.poly_buf.capacity()
            + self.trans_buf.capacity()
            + self.num_buf.capacity()
            + self.den_buf.capacity()
            + self.inv_buf.capacity()
            + self.out_buf.capacity())
            * elem_sz
            + self.packed_out.capacity();
        let cache_bytes = self.newton_cache.as_ref().map_or(0, |c| {
            c.y_powers
                .iter()
                .map(|v| v.capacity() * elem_sz)
                .sum::<usize>()
        });
        buf_bytes + cache_bytes
    }

    /// Ensure reusable scratch buffers can hold at least `len` elements and
    /// `poly_cap` input polynomial coefficients without reallocating on later calls.
    pub(crate) fn ensure_scratch(&mut self, len: usize, poly_cap: usize) -> Result<(), Error> {
        reserve_zeroed(&mut self.poly_buf, poly_cap)?;
        reserve_zeroed(&mut self.trans_buf, len)?;
        reserve_zeroed(&mut self.num_buf, len)?;
        reserve_zeroed(&mut self.den_buf, len)?;
        reserve_zeroed(&mut self.inv_buf, len)?;
        reserve_zeroed(&mut self.out_buf, len)?;
        let bytes = checked_mul(len, F::BYTES, "packed jet output buffer")?;
        if self.packed_out.capacity() < bytes {
            self.packed_out
                .try_reserve(bytes - self.packed_out.len())
                .map_err(|_| Error::ReserveFailed { bytes })?;
        }
        if self.packed_out.len() < bytes {
            self.packed_out.resize(bytes, 0);
        }
        Ok(())
    }

    /// Warm (or reuse) the Newton cache for an unramified rational place
    /// `(alpha, Y_beta)` of a simple extension, computing user `y`-powers
    /// `y^j(alpha + T) mod T^precision`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_simple_newton_cache(
        &mut self,
        field_token: &FieldToken,
        place_key: &PlaceKey,
        alpha: Elem<F>,
        y_tilde_beta: Elem<F>,
        eq: &MonicEquation<F>,
        leading_y_coeff: &Polynomial<F>,
        precision: usize,
        min_poly_coeffs: usize,
    ) -> Result<(), Error> {
        let already_warm = self.newton_cache.as_ref().is_some_and(|c| {
            c.field_token.same(field_token)
                && c.place_key == *place_key
                && c.precision >= precision
                && c.max_poly_coeffs >= min_poly_coeffs
        });
        if already_warm {
            return self.ensure_scratch(precision, min_poly_coeffs);
        }

        let target_prec = precision.max(1);
        let max_eq_coeffs = eq
            .coeffs
            .iter()
            .map(Polynomial::coefficient_count)
            .chain(core::iter::once(leading_y_coeff.coefficient_count()))
            .max()
            .unwrap_or(1)
            .max(min_poly_coeffs)
            .max(target_prec);

        let jet_plan = JetPlan::new(alpha, target_prec, max_eq_coeffs)?;
        let mut jet_scratch = jet_plan.scratch(1)?;

        // Translate equation coefficients a_j(alpha + T) mod T^{target_prec}.
        let n = eq.degree;
        let mut eq_trans = try_reserve_vec(n, "translated equation rows")?;
        let mut tmp_in = vec![Elem::<F>::ZERO; max_eq_coeffs];
        let mut tmp_out = vec![Elem::<F>::ZERO; target_prec];
        for aj in &eq.coeffs {
            let count = aj.coefficient_count();
            for (k, slot) in tmp_in.iter_mut().take(count).enumerate() {
                *slot = aj.coefficient(k);
            }
            tmp_out.fill(Elem::<F>::ZERO);
            jet_plan.evaluate_into(&tmp_in[..count], &mut jet_scratch, &mut tmp_out);
            eq_trans.push(Polynomial::from_coefficients(&tmp_out)?);
        }

        // Quadratic Newton lifting of Y(alpha + T) mod T^{target_prec}:
        // Y_{2k} = Y_k - f_tilde(alpha + T, Y_k) / (df_tilde/dY)(alpha + T, Y_k) mod T^{2k}.
        let y_tilde_series = lift_monic_root_newton(&eq_trans, n, y_tilde_beta, target_prec)?;

        // Convert Y(alpha + T) back to user generator y(alpha + T) = Y(alpha + T) / c_n(alpha + T).
        let y_user_series = if leading_y_coeff.is_one() {
            y_tilde_series
        } else {
            let count = leading_y_coeff.coefficient_count();
            for (k, slot) in tmp_in.iter_mut().take(count).enumerate() {
                *slot = leading_y_coeff.coefficient(k);
            }
            tmp_out.fill(Elem::<F>::ZERO);
            jet_plan.evaluate_into(&tmp_in[..count], &mut jet_scratch, &mut tmp_out);
            let cn_series = Polynomial::from_coefficients(&tmp_out)?;
            poly_ring::poly::series_divide(&y_tilde_series, &cn_series, target_prec)
                .map_err(|_| Error::DivisionByZero)?
        };

        // Precompute powers 1, y, ..., y^{n-1} mod T^{target_prec} as flat Vec<Elem<F>>.
        let mut y_powers: Vec<Vec<Elem<F>>> = try_reserve_vec(n, "lifted y powers")?;
        let mut cur = Polynomial::one()?;
        for j in 0..n {
            let mut slice = vec![Elem::<F>::ZERO; target_prec];
            for (k, slot) in slice.iter_mut().enumerate() {
                *slot = cur.coefficient(k);
            }
            y_powers.push(slice);
            if j + 1 < n {
                cur = cur.multiply_truncated(&y_user_series, target_prec)?;
            }
        }

        self.ensure_scratch(target_prec, max_eq_coeffs)?;
        self.newton_cache = Some(NewtonCache {
            field_token: field_token.clone(),
            place_key: place_key.clone(),
            precision: target_prec,
            max_poly_coeffs: max_eq_coeffs,
            jet_plan,
            jet_scratch,
            y_powers,
        });
        Ok(())
    }

    /// Warm (or reuse) a degree-1 `JetPlan` cache for a finite rational place
    /// `x - alpha` on `RationalField<F>`.
    pub(crate) fn ensure_rational_jet_cache(
        &mut self,
        field_token: &FieldToken,
        place_key: &PlaceKey,
        alpha: Elem<F>,
        precision: usize,
        min_poly_coeffs: usize,
    ) -> Result<(), Error> {
        let already_warm = self.newton_cache.as_ref().is_some_and(|c| {
            c.field_token.same(field_token)
                && c.place_key == *place_key
                && c.precision >= precision
                && c.max_poly_coeffs >= min_poly_coeffs
        });
        if already_warm {
            return self.ensure_scratch(precision, min_poly_coeffs);
        }
        let target_prec = precision.max(1);
        let max_c = min_poly_coeffs.max(target_prec).max(1);
        let jet_plan = JetPlan::new(alpha, target_prec, max_c)?;
        let jet_scratch = jet_plan.scratch(1)?;
        let mut one = vec![Elem::<F>::ZERO; target_prec];
        one[0] = Elem::<F>::ONE;
        self.ensure_scratch(target_prec, max_c)?;
        self.newton_cache = Some(NewtonCache {
            field_token: field_token.clone(),
            place_key: place_key.clone(),
            precision: target_prec,
            max_poly_coeffs: max_c,
            jet_plan,
            jet_scratch,
            y_powers: vec![one],
        });
        Ok(())
    }
}

fn reserve_zeroed<F: FieldBuffer>(buf: &mut Vec<Elem<F>>, len: usize) -> Result<(), Error> {
    if buf.capacity() < len {
        let bytes = checked_mul(len, core::mem::size_of::<Elem<F>>(), "workspace slice")?;
        buf.try_reserve(len - buf.len())
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    if buf.len() < len {
        buf.resize(len, Elem::<F>::ZERO);
    }
    Ok(())
}

/// Quadratic Newton lifting for a simple root `Y(T) mod T^prec` of
/// `f_tilde(T, Y) = Y^n + sum_{j=0}^{n-1} eq_trans[j](T) * Y^j = 0` with
/// `Y(0) = y0` and `(df/dY)(0, y0) != 0`.
pub(crate) fn lift_monic_root_newton<F: FieldBuffer>(
    eq_trans: &[Polynomial<F>],
    n: usize,
    y0: Elem<F>,
    prec: usize,
) -> Result<Polynomial<F>, Error> {
    if prec == 0 {
        return Ok(Polynomial::zero());
    }
    let mut y = Polynomial::constant(y0)?;
    let mut cur_prec = 1_usize;
    while cur_prec < prec {
        let next_prec = cur_prec.saturating_mul(2).min(prec);
        // Evaluate f(T, y) and f_Y(T, y) mod T^{next_prec} via Horner.
        let mut f_val = Polynomial::one()?;
        let mut fy_val = Polynomial::constant(crate::geometry::elem_from_usize::<F>(n))?;
        for j in (0..n).rev() {
            f_val = f_val.multiply_truncated(&y, next_prec)?;
            let mut coeff = eq_trans[j].clone();
            coeff.truncate(next_prec);
            f_val.add_assign(&coeff)?;
            if j > 0 {
                fy_val = fy_val.multiply_truncated(&y, next_prec)?;
                let factor = crate::geometry::elem_from_usize::<F>(j);
                if !factor.is_zero() {
                    let mut dcoeff = eq_trans[j].scaled(factor);
                    dcoeff.truncate(next_prec);
                    fy_val.add_assign(&dcoeff)?;
                }
            }
        }
        let step = poly_ring::poly::series_divide(&f_val, &fy_val, next_prec).map_err(|_| {
            Error::SingularModel {
                reason: "Newton lift encountered ramified derivative",
            }
        })?;
        y.sub_assign(&step)?;
        y.truncate(next_prec);
        cur_prec = next_prec;
    }
    Ok(y)
}

/// Zero-allocation in-place truncated power-series inversion `inv = a^{-1} mod T^n`
/// for `a[0] != 0`, writing into pre-allocated `inv[..n]`.
pub(crate) fn invert_series_in_place<F: FieldBuffer>(a: &[Elem<F>], inv: &mut [Elem<F>], n: usize) {
    debug_assert!(a.len() >= n && inv.len() >= n);
    if n == 0 {
        return;
    }
    let inv0 = a[0].inv();
    inv[0] = inv0;
    for k in 1..n {
        let mut sum = Elem::<F>::ZERO;
        for j in 1..=k {
            let aj = a[j];
            if !aj.is_zero() {
                let b = inv[k - j];
                if !b.is_zero() {
                    sum = sum.add(aj.mul(b));
                }
            }
        }
        inv[k] = sum.neg().mul(inv0);
    }
}

/// Zero-allocation in-place truncated series multiplication `out = a * b mod T^n`.
pub(crate) fn mul_series_in_place<F: FieldBuffer>(
    a: &[Elem<F>],
    b: &[Elem<F>],
    out: &mut [Elem<F>],
    n: usize,
) {
    out[..n].fill(Elem::<F>::ZERO);
    for (i, &ai) in a.iter().take(n).enumerate() {
        if ai.is_zero() {
            continue;
        }
        for (j, &bj) in b.iter().take(n - i).enumerate() {
            if !bj.is_zero() {
                out[i + j] = out[i + j].add(ai.mul(bj));
            }
        }
    }
}

/// Zero-allocation in-place truncated series multiply-accumulate `acc += a * b mod T^n`.
pub(crate) fn mac_series_in_place<F: FieldBuffer>(
    a: &[Elem<F>],
    b: &[Elem<F>],
    acc: &mut [Elem<F>],
    n: usize,
) {
    for (i, &ai) in a.iter().take(n).enumerate() {
        if ai.is_zero() {
            continue;
        }
        for (j, &bj) in b.iter().take(n - i).enumerate() {
            if !bj.is_zero() {
                acc[i + j] = acc[i + j].add(ai.mul(bj));
            }
        }
    }
}
