//! Checked integer geometry, fallible vector reservation, and finite-field
//! characteristic helpers.

use alloc::vec::Vec;
use core::mem::size_of;

use fgf::prime::PrimeIdentity;
use fgf::{Elem, Field, FieldBuffer, FieldElem};
use poly_ring::poly::{IrreducibleFactor, ModulusPlan, Polynomial};

use crate::error::Error;

/// Prime characteristic `p` of `F`.
#[inline]
pub(crate) const fn characteristic<F: Field>() -> u64 {
    <F::Characteristic as PrimeIdentity>::CHARACTERISTIC
}

/// Map a small `usize` integer `k` into the prime subfield of `F` via `k mod p`.
#[inline]
pub(crate) fn elem_from_usize<F: FieldBuffer>(k: usize) -> Elem<F> {
    let p = characteristic::<F>();
    let rem = (k as u128) % u128::from(p);
    let residue = u64::try_from(rem).expect("residue mod characteristic fits u64");
    Elem::<F>::from_residue(residue).expect("residue below characteristic is valid")
}

/// Map a signed `i64` integer `k` into the prime subfield of `F`.
#[inline]
pub(crate) fn elem_from_i64<F: FieldBuffer>(k: i64) -> Elem<F> {
    let p = i128::from(characteristic::<F>());
    let mut rem = i128::from(k) % p;
    if rem < 0 {
        rem += p;
    }
    let residue = u64::try_from(rem).expect("nonnegative residue mod p fits u64");
    Elem::<F>::from_residue(residue).expect("residue below characteristic is valid")
}

/// Checked `usize` addition returning `Error::GeometryOverflow`.
#[inline]
pub(crate) fn checked_add(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::GeometryOverflow { resource })
}

/// Checked `usize` multiplication returning `Error::GeometryOverflow`.
#[inline]
pub(crate) fn checked_mul(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::GeometryOverflow { resource })
}

/// Checked `i64` addition returning `Error::GeometryOverflow`.
#[inline]
pub(crate) fn checked_add_i64(a: i64, b: i64, resource: &'static str) -> Result<i64, Error> {
    a.checked_add(b).ok_or(Error::GeometryOverflow { resource })
}

/// Checked `i64` multiplication returning `Error::GeometryOverflow`.
#[inline]
pub(crate) fn checked_mul_i64(a: i64, b: i64, resource: &'static str) -> Result<i64, Error> {
    a.checked_mul(b).ok_or(Error::GeometryOverflow { resource })
}

/// Fallibly allocate a `Vec<T>` with exact capacity `len`.
pub(crate) fn try_reserve_vec<T>(len: usize, resource: &'static str) -> Result<Vec<T>, Error> {
    let bytes = checked_mul(len, size_of::<T>(), resource)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| Error::ReserveFailed { bytes })?;
    Ok(out)
}

/// Compute floor division `a / b` for `b > 0` in exact `i64` arithmetic.
#[inline]
pub(crate) const fn div_floor_i64(a: i64, b: i64) -> i64 {
    let q = a / b;
    let r = a % b;
    if r != 0 && a < 0 { q - 1 } else { q }
}

/// Compute ceil division `a / b` for `b > 0` in exact `i64` arithmetic.
#[inline]
pub(crate) const fn div_ceil_i64(a: i64, b: i64) -> i64 {
    let q = a / b;
    let r = a % b;
    if r != 0 && a > 0 { q + 1 } else { q }
}

/// Checked `p^exp` in `u128`.
pub(crate) fn checked_pow_u128(base: u128, exp: u32) -> Option<u128> {
    base.checked_pow(exp)
}

/// Checked `p^exp` converted to `usize`, returning `Error::ResourceLimit` on overflow.
pub(crate) fn pow_u128_limit(
    base: u128,
    exp: u32,
    resource: &'static str,
    limit: usize,
) -> Result<usize, Error> {
    let val = checked_pow_u128(base, exp).ok_or(Error::ResourceLimit {
        resource,
        required: usize::MAX,
        limit,
    })?;
    usize::try_from(val).map_err(|_| Error::ResourceLimit {
        resource,
        required: usize::MAX,
        limit,
    })
}

/// Checked `i64 -> usize` conversion returning `Error::GeometryOverflow`.
#[inline]
pub(crate) fn to_usize_checked(v: i64, resource: &'static str) -> Result<usize, Error> {
    usize::try_from(v).map_err(|_| Error::GeometryOverflow { resource })
}

/// Checked `usize -> i64` conversion returning `Error::GeometryOverflow`.
#[inline]
pub(crate) fn to_i64_checked(v: usize, resource: &'static str) -> Result<i64, Error> {
    i64::try_from(v).map_err(|_| Error::GeometryOverflow { resource })
}

/// Checked `u64 -> usize` conversion returning `Error::GeometryOverflow`.
#[inline]
pub(crate) fn u64_to_usize_checked(v: u64, resource: &'static str) -> Result<usize, Error> {
    usize::try_from(v).map_err(|_| Error::GeometryOverflow { resource })
}

/// Build a [`ModulusPlan`] mapping invalid-modulus failures to
/// `Error::InvalidPolynomial`.
pub(crate) fn new_modulus_plan<F: FieldBuffer>(
    modulus: &Polynomial<F>,
    reason: &'static str,
) -> Result<ModulusPlan<F>, Error> {
    ModulusPlan::new(modulus).map_err(|_| Error::InvalidPolynomial { reason })
}

/// Exact polynomial division mapping failure to `Error::GeometryOverflow`.
pub(crate) fn divide_exact_checked<F: FieldBuffer>(
    num: &Polynomial<F>,
    den: &Polynomial<F>,
    resource: &'static str,
) -> Result<Polynomial<F>, Error> {
    num.divide_exact(den)
        .map_err(|_| Error::GeometryOverflow { resource })
}

/// Univariate polynomial factorization mapping failure to `Error::GeometryOverflow`.
pub(crate) fn factor_checked<F: FieldBuffer>(
    poly: &Polynomial<F>,
    resource: &'static str,
) -> Result<Vec<IrreducibleFactor<F>>, Error> {
    poly.factor()
        .map_err(|_| Error::GeometryOverflow { resource })
}

/// Modular inverse in `plan`, mapping non-units to `Error::DivisionByZero`.
pub(crate) fn plan_inv_checked<F: FieldBuffer>(
    plan: &ModulusPlan<F>,
    elem: &Polynomial<F>,
) -> Result<Polynomial<F>, Error> {
    plan.inverse(elem).map_err(|_| Error::DivisionByZero)
}

#[cfg(test)]
mod tests {
    use fgf::{FiniteField, binary};

    use super::*;

    type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;

    #[test]
    fn geometry_checked_helpers_cover_error_and_edge_paths() {
        assert!(matches!(
            checked_add(usize::MAX, 1, "a"),
            Err(Error::GeometryOverflow { resource: "a" })
        ));
        assert!(matches!(
            checked_mul(usize::MAX, 2, "b"),
            Err(Error::GeometryOverflow { resource: "b" })
        ));
        assert!(matches!(
            checked_add_i64(i64::MAX, 1, "c"),
            Err(Error::GeometryOverflow { resource: "c" })
        ));
        assert!(matches!(
            checked_mul_i64(i64::MAX, 2, "d"),
            Err(Error::GeometryOverflow { resource: "d" })
        ));
        assert_eq!(div_floor_i64(-3, 2), -2);
        assert_eq!(div_floor_i64(-4, 2), -2);
        assert_eq!(div_floor_i64(3, 2), 1);
        assert_eq!(div_ceil_i64(3, 2), 2);
        assert_eq!(div_ceil_i64(-3, 2), -1);
        assert!(matches!(
            pow_u128_limit(2, 200, "p", 10),
            Err(Error::ResourceLimit { resource: "p", .. })
        ));
        assert!(matches!(
            pow_u128_limit(2, 100, "p", 10),
            Err(Error::ResourceLimit { resource: "p", .. })
        ));
        assert!(matches!(
            to_usize_checked(-1, "u"),
            Err(Error::GeometryOverflow { resource: "u" })
        ));
        assert_eq!(to_usize_checked(5, "u").unwrap(), 5);
        assert_eq!(to_i64_checked(5, "i").unwrap(), 5);
        assert!(matches!(
            to_i64_checked(usize::MAX, "i"),
            Err(Error::GeometryOverflow { resource: "i" })
        ));
        assert_eq!(u64_to_usize_checked(5, "u64").unwrap(), 5);
        assert!(matches!(
            try_reserve_vec::<u64>(usize::MAX / 2, "v"),
            Err(Error::GeometryOverflow { resource: "v" })
        ));
        assert!(matches!(
            new_modulus_plan::<Gf4>(&Polynomial::zero(), "zero mod"),
            Err(Error::InvalidPolynomial { reason: "zero mod" })
        ));
        let x = Polynomial::<Gf4>::from_coefficients(&[Elem::ZERO, Elem::ONE]).unwrap();
        let one = Polynomial::<Gf4>::one().unwrap();
        assert!(matches!(
            divide_exact_checked(&one, &x, "div"),
            Err(Error::GeometryOverflow { resource: "div" })
        ));
        let plan = new_modulus_plan(&x, "x").unwrap();
        assert!(matches!(
            plan_inv_checked(&plan, &Polynomial::zero()),
            Err(Error::DivisionByZero)
        ));
        assert!(matches!(
            factor_checked::<Gf4>(&Polynomial::zero(), "fac"),
            Err(Error::GeometryOverflow { resource: "fac" })
        ));
    }
}
