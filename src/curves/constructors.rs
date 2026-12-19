//! Named curve and recursive tower constructors (`projective_line`,
//! `elliptic`, `hyperelliptic`, `c_ab`, `artin_schreier`, `kummer`,
//! `hermitian`, `norm_trace`, `suzuki`, `klein_quartic`,
//! `garcia_stichtenoth_wild`, `garcia_stichtenoth_tame`).
//!
//! Every constructor takes `F: fgf::FieldBuffer` alone (no inline `const`
//! assertions, no `BinaryField` trait bound) and reports incompatible constant
//! fields or parameters uniformly via [`Error::UnsupportedField`],
//! [`Error::InvalidCurveParameters`], and [`Error::SingularModel`] (`E4`).

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use order_domain::quotient::GroebnerBasis;
use poly_ring::poly::{
    BivariatePolynomial, MonomialOrder, MultiIndex, Polynomial, SparsePolynomial, Term,
};

use crate::curves::family::{Curve, Family};
use crate::error::Error;
use crate::field::{FunctionField, RationalField, RecursiveTower, SimpleExtension, TowerStep};
use crate::geometry::{characteristic, checked_pow_u128, elem_from_usize, pow_u128_limit};
use crate::params::Limits;
use crate::place::Place;

/// Construct the genus-0 projective line `P^1 = Fq(x)`.
///
/// # Errors
///
/// Returns [`Error::ReserveFailed`] on allocation failure.
pub fn projective_line<F: FieldBuffer>() -> Result<Curve<F>, Error> {
    let rf = RationalField::<F>::new()?;
    let pole = rf.infinite_place();
    Ok(Curve::new(
        Family::ProjectiveLine,
        FunctionField::from(rf),
        Some(pole),
    ))
}

/// Construct a nonsingular elliptic curve in general Weierstrass form
/// `y^2 + a1*x*y + a3*y = x^3 + a2*x^2 + a4*x + a6` (exact in every
/// characteristic, including characteristics 2 and 3).
///
/// # Errors
///
/// Returns [`Error::SingularModel`] if the exact Tate discriminant vanishes,
/// or [`Error::ResourceLimit`] if limits are exceeded.
pub fn elliptic<F: FieldBuffer>(
    a1: Elem<F>,
    a2: Elem<F>,
    a3: Elem<F>,
    a4: Elem<F>,
    a6: Elem<F>,
    limits: Limits,
) -> Result<Curve<F>, Error> {
    // Exact Tate discriminant (valid in char 2, 3, and all char >= 5):
    let c2 = elem_from_usize::<F>(2);
    let c4 = elem_from_usize::<F>(4);
    let c8 = elem_from_usize::<F>(8);
    let c9 = elem_from_usize::<F>(9);
    let c27 = elem_from_usize::<F>(27);

    let b2 = a1.mul(a1).add(c4.mul(a2));
    let b4 = c2.mul(a4).add(a1.mul(a3));
    let b6 = a3.mul(a3).add(c4.mul(a6));
    let b8 = a1
        .mul(a1)
        .mul(a6)
        .add(c4.mul(a2).mul(a6))
        .sub(a1.mul(a3).mul(a4))
        .add(a2.mul(a3).mul(a3))
        .sub(a4.mul(a4));

    let delta = b2
        .mul(b2)
        .mul(b8)
        .neg()
        .sub(c8.mul(b4).mul(b4).mul(b4))
        .sub(c27.mul(b6).mul(b6))
        .add(c9.mul(b2).mul(b4).mul(b6));

    if delta.is_zero() {
        return Err(Error::SingularModel {
            reason: "Weierstrass discriminant vanishes",
        });
    }

    // y^2 + (a1*x + a3)*y - (x^3 + a2*x^2 + a4*x + a6) = 0
    let row0 =
        Polynomial::from_coefficients(&[a6.neg(), a4.neg(), a2.neg(), Elem::<F>::ONE.neg()])?;
    let row1 = Polynomial::from_coefficients(&[a3, a1])?;
    let row2 = Polynomial::one()?;
    let eq = BivariatePolynomial::from_y_coefficients(vec![row0, row1, row2]);
    let ext = SimpleExtension::new(eq, limits)?;
    let ff = FunctionField::from(ext);
    let pole = ff.infinite_places().first().and_then(Place::as_rational);
    Ok(Curve::new(Family::Elliptic, ff, pole))
}

/// Construct a nonsingular hyperelliptic curve `y^2 + h(x)*y = f(x)` of
/// genus `g >= 1`.
///
/// # Errors
///
/// Returns [`Error::InvalidCurveParameters`] if `max(deg f, 2*deg h) < 3`,
/// [`Error::SingularModel`] if the affine equation is singular or the
/// normalized genus is `0`, or [`Error::Inseparable`] / [`Error::Reducible`].
#[allow(clippy::needless_pass_by_value)]
pub fn hyperelliptic<F: FieldBuffer>(
    h: Polynomial<F>,
    f: Polynomial<F>,
    limits: Limits,
) -> Result<Curve<F>, Error> {
    let deg_f = f.degree().unwrap_or(0);
    let deg_h2 = h.degree().map_or(0, |d| 2 * d);
    let bound = deg_f.max(deg_h2);
    if bound < 3 {
        return Err(Error::InvalidCurveParameters {
            reason: "hyperelliptic curve requires max(deg(f), 2*deg(h)) >= 3",
        });
    }
    let eq = BivariatePolynomial::from_y_coefficients(vec![f.negated(), h, Polynomial::one()?]);
    if !is_affine_smooth(&eq, limits)? {
        return Err(Error::SingularModel {
            reason: "hyperelliptic affine model has a singular point",
        });
    }
    let ext = SimpleExtension::new(eq, limits)?;
    if ext.genus() == 0 {
        return Err(Error::SingularModel {
            reason: "hyperelliptic equation degenerates to genus 0",
        });
    }
    let ff = FunctionField::from(ext);
    let pole = if ff.infinite_places().len() == 1 {
        ff.infinite_places()[0].as_rational()
    } else {
        None
    };
    Ok(Curve::new(Family::Hyperelliptic, ff, pole))
}

/// Construct a smooth `C_{a, b}` plane curve with `gcd(a, b) == 1` (`a, b >= 2`).
///
/// Validates that `equation(x, y)` has nonzero `x^b` and `y^a` terms, every
/// monomial `x^i y^j` satisfies `a*i + b*j <= a*b`, and the affine curve is
/// smooth of exact genus `(a - 1)(b - 1) / 2`.
///
/// # Errors
///
/// Returns [`Error::InvalidCurveParameters`], [`Error::SingularModel`], or
/// [`Error::ResourceLimit`].
pub fn c_ab<F: FieldBuffer>(
    equation: BivariatePolynomial<F>,
    a: usize,
    b: usize,
    limits: Limits,
) -> Result<Curve<F>, Error> {
    if a < 2 || b < 2 || gcd_usize(a, b) != 1 {
        return Err(Error::InvalidCurveParameters {
            reason: "C_{a,b} curve requires a >= 2, b >= 2, and gcd(a, b) == 1",
        });
    }
    let bound = a.checked_mul(b).ok_or(Error::GeometryOverflow {
        resource: "C_{a,b} weight bound",
    })?;
    if equation.y_degree() != Some(a) {
        return Err(Error::InvalidCurveParameters {
            reason: "C_{a,b} equation y-degree must equal a",
        });
    }
    let mut has_ya = false;
    let mut has_xb = false;
    for (j, row) in equation.y_coefficients().iter().enumerate() {
        let Some(dx) = row.degree() else {
            continue;
        };
        for i in 0..=dx {
            if row.coefficient(i).is_zero() {
                continue;
            }
            let w = a * i + b * j;
            if w > bound {
                return Err(Error::InvalidCurveParameters {
                    reason: "C_{a,b} equation contains term exceeding weight a*b",
                });
            }
            if j == a && i == 0 {
                has_ya = true;
            }
            if j == 0 && i == b {
                has_xb = true;
            }
        }
    }
    if !has_ya || !has_xb {
        return Err(Error::InvalidCurveParameters {
            reason: "C_{a,b} equation must contain both y^a and x^b terms",
        });
    }
    let ext = SimpleExtension::new(equation, limits)?;
    let expected_genus = (a - 1) * (b - 1) / 2;
    if ext.genus() != expected_genus {
        return Err(Error::SingularModel {
            reason: "C_{a,b} model is singular (genus below (a-1)(b-1)/2)",
        });
    }
    let ff = FunctionField::from(ext);
    let pole = ff.infinite_places().first().and_then(Place::as_rational);
    Ok(Curve::new(Family::Cab, ff, pole))
}

/// Construct an Artin–Schreier curve `y^r + y = f(x)` where `r = p^s >= 2` is
/// a power of `char(F)` and `gcd(deg(f), char(F)) == 1`.
///
/// # Errors
///
/// Returns [`Error::UnsupportedField`] / [`Error::InvalidCurveParameters`] if
/// `r` or `deg(f)` violates the Artin–Schreier hypotheses.
#[allow(clippy::needless_pass_by_value)]
pub fn artin_schreier<F: FieldBuffer>(
    r: usize,
    f: Polynomial<F>,
    limits: Limits,
) -> Result<Curve<F>, Error> {
    let p = characteristic::<F>();
    if r < 2 || !is_power_of(r as u64, p) {
        return Err(Error::UnsupportedField {
            family: "artin_schreier",
            reason: "Artin-Schreier degree r must be a power p^s >= 2 of the field characteristic",
        });
    }
    let Some(m) = f.degree() else {
        return Err(Error::InvalidCurveParameters {
            reason: "Artin-Schreier polynomial f(x) must have positive degree",
        });
    };
    if m == 0 || (m as u64).is_multiple_of(p) {
        return Err(Error::InvalidCurveParameters {
            reason: "Artin-Schreier requires deg(f) >= 1 coprime to characteristic",
        });
    }
    let mut rows = vec![Polynomial::zero(); r + 1];
    rows[0] = f.negated();
    rows[1] = Polynomial::one()?;
    rows[r] = Polynomial::one()?;
    let eq = BivariatePolynomial::from_y_coefficients(rows);
    let ext = SimpleExtension::new(eq, limits)?;
    let ff = FunctionField::from(ext);
    let pole = ff.infinite_places().first().and_then(Place::as_rational);
    Ok(Curve::new(Family::ArtinSchreier, ff, pole))
}

/// Construct a tame Kummer curve `y^degree = f(x)` with `degree >= 2` and
/// `gcd(degree, char(F)) == 1`.
///
/// # Errors
///
/// Returns [`Error::UnsupportedField`] if `char(F) | degree`,
/// [`Error::InvalidCurveParameters`] if `degree < 2` or `f` is constant, or
/// [`Error::Reducible`] / [`Error::ConstantFieldExtension`].
#[allow(clippy::needless_pass_by_value)]
pub fn kummer<F: FieldBuffer>(
    degree: usize,
    f: Polynomial<F>,
    limits: Limits,
) -> Result<Curve<F>, Error> {
    let p = characteristic::<F>();
    if degree < 2 {
        return Err(Error::InvalidCurveParameters {
            reason: "Kummer degree must be >= 2",
        });
    }
    if (degree as u64).is_multiple_of(p) {
        return Err(Error::UnsupportedField {
            family: "kummer",
            reason: "Kummer curve requires degree coprime to field characteristic",
        });
    }
    if f.degree().is_none_or(|d| d == 0) {
        return Err(Error::InvalidCurveParameters {
            reason: "Kummer polynomial f(x) must have positive degree",
        });
    }
    let mut rows = vec![Polynomial::zero(); degree + 1];
    rows[0] = f.negated();
    rows[degree] = Polynomial::one()?;
    let eq = BivariatePolynomial::from_y_coefficients(rows);
    let ext = SimpleExtension::new(eq, limits)?;
    let ff = FunctionField::from(ext);
    let pole = if ff.infinite_places().len() == 1 {
        ff.infinite_places()[0].as_rational()
    } else {
        None
    };
    Ok(Curve::new(Family::Kummer, ff, pole))
}

/// Construct the maximal Hermitian curve `y^q + y = x^{q + 1}` over `F_{q^2}`
/// (`genus = q(q - 1) / 2`, `q^3 + 1` rational places).
///
/// # Errors
///
/// Returns [`Error::UnsupportedField`] if `F::DEGREE` is odd (not a quadratic
/// extension `F_{q^2}`), or [`Error::ResourceLimit`] if `q` exceeds `limits`.
pub fn hermitian<F: FieldBuffer>(limits: Limits) -> Result<Curve<F>, Error> {
    check_even_degree(
        F::DEGREE,
        "hermitian",
        "Hermitian curve requires a square-order finite field F_{q^2} (even degree)",
    )?;
    let q = pow_u128_limit(
        u128::from(characteristic::<F>()),
        F::DEGREE / 2,
        "Hermitian parameter q",
        limits.max_extension_degree(),
    )?;
    limits.check_extension_degree(q)?;

    let mut x_qp1 = vec![Elem::<F>::ZERO; q + 2];
    x_qp1[q + 1] = Elem::<F>::ONE.neg();
    let mut rows = vec![Polynomial::zero(); q + 1];
    rows[0] = Polynomial::from_coefficients(&x_qp1)?;
    rows[1] = Polynomial::one()?;
    rows[q] = Polynomial::one()?;
    let eq = BivariatePolynomial::from_y_coefficients(rows);
    let ext = SimpleExtension::new(eq, limits)?;
    let ff = FunctionField::from(ext);
    let pole = ff.infinite_places().first().and_then(Place::as_rational);
    Ok(Curve::new(Family::Hermitian, ff, pole))
}

/// Construct the Norm–Trace curve
/// `y^{q^{r-1}} + ... + y^q + y = x^{(q^r - 1) / (q - 1)}` over `F_{q^r}`
/// (`r >= 2`, `r | F::DEGREE`).
///
/// # Errors
///
/// Returns [`Error::InvalidCurveParameters`] if `r < 2`,
/// [`Error::UnsupportedField`] if `r` does not divide `F::DEGREE`, or
/// [`Error::ResourceLimit`] if `q^{r - 1}` exceeds `limits`.
pub fn norm_trace<F: FieldBuffer>(r: usize, limits: Limits) -> Result<Curve<F>, Error> {
    let (r_u32, sub_deg) = check_norm_trace_params(F::DEGREE, r)?;
    let p = u128::from(characteristic::<F>());
    let q = pow_u128_limit(
        p,
        sub_deg,
        "Norm-Trace parameter q",
        limits.max_extension_degree(),
    )?;
    let y_deg = pow_u128_limit(
        q as u128,
        r_u32 - 1,
        "Norm-Trace y-degree",
        limits.max_extension_degree(),
    )?;
    limits.check_extension_degree(y_deg)?;

    let q_r = checked_pow_u128(q as u128, r_u32).ok_or(Error::ResourceLimit {
        resource: "Norm-Trace x-degree",
        required: usize::MAX,
        limit: limits.max_coefficient_degree(),
    })?;
    let x_deg = usize::try_from((q_r - 1) / (q as u128 - 1)).unwrap_or(usize::MAX);
    limits.check_coefficient_degree(x_deg)?;

    let mut x_coeffs = vec![Elem::<F>::ZERO; x_deg + 1];
    x_coeffs[x_deg] = Elem::<F>::ONE.neg();
    let mut rows = vec![Polynomial::zero(); y_deg + 1];
    rows[0] = Polynomial::from_coefficients(&x_coeffs)?;
    let mut q_pow = 1_usize;
    for _ in 0..r {
        rows[q_pow] = Polynomial::one()?;
        q_pow = q_pow.saturating_mul(q);
    }
    let eq = BivariatePolynomial::from_y_coefficients(rows);
    let ext = SimpleExtension::new(eq, limits)?;
    let ff = FunctionField::from(ext);
    let pole = ff.infinite_places().first().and_then(Place::as_rational);
    Ok(Curve::new(Family::NormTrace, ff, pole))
}

/// Construct the optimal Suzuki curve `y^q - y = x^{q_0} (x^q - x)` over
/// `F_q` where `q = 2^{2m + 1}` (`m >= 1`, `q_0 = 2^m`, `genus = q_0 (q - 1)`).
///
/// Requires only `F: FieldBuffer` (no `BinaryField` trait bound); returns
/// [`Error::UnsupportedField`] if `char(F) != 2` or `F::DEGREE` is not an odd
/// integer `>= 3`.
///
/// # Errors
///
/// Returns [`Error::UnsupportedField`] or [`Error::ResourceLimit`].
pub fn suzuki<F: FieldBuffer>(limits: Limits) -> Result<Curve<F>, Error> {
    let m = check_suzuki_field(characteristic::<F>(), F::DEGREE)?;
    let q = pow_u128_limit(
        2,
        F::DEGREE,
        "Suzuki parameter q",
        limits.max_extension_degree(),
    )?;
    let q0 = 1_usize << m;
    limits.check_extension_degree(q)?;
    limits.check_coefficient_degree(q + q0)?;

    // y^q + y + x^{q + q0} + x^{q0 + 1} = 0 (char 2: subtraction == addition).
    let mut x_coeffs = vec![Elem::<F>::ZERO; q + q0 + 1];
    x_coeffs[q0 + 1] = Elem::<F>::ONE;
    x_coeffs[q + q0] = Elem::<F>::ONE;
    let mut rows = vec![Polynomial::zero(); q + 1];
    rows[0] = Polynomial::from_coefficients(&x_coeffs)?;
    rows[1] = Polynomial::one()?;
    rows[q] = Polynomial::one()?;
    let eq = BivariatePolynomial::from_y_coefficients(rows);
    let ext = SimpleExtension::new(eq, limits)?;
    let ff = FunctionField::from(ext);
    let pole = ff.infinite_places().first().and_then(Place::as_rational);
    Ok(Curve::new(Family::Suzuki, ff, pole))
}

/// Construct the Klein quartic `y^3 + x^3*y + x = 0` (`g = 3`, two infinite
/// places with ramification indices `1` and `2`, nonsingular in every
/// characteristic `!= 7`).
///
/// # Errors
///
/// Returns [`Error::UnsupportedField`] in characteristic `7`, or
/// [`Error::ResourceLimit`] if limits are too small.
pub fn klein_quartic<F: FieldBuffer>(limits: Limits) -> Result<Curve<F>, Error> {
    check_char_ne(
        characteristic::<F>(),
        7,
        "klein_quartic",
        "Klein quartic y^3 + x^3*y + x = 0 is singular in characteristic 7",
    )?;
    let row0 = Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
    let row1 = Polynomial::from_coefficients(&[
        Elem::<F>::ZERO,
        Elem::<F>::ZERO,
        Elem::<F>::ZERO,
        Elem::<F>::ONE,
    ])?;
    let row2 = Polynomial::zero();
    let row3 = Polynomial::one()?;
    let eq = BivariatePolynomial::from_y_coefficients(vec![row0, row1, row2, row3]);
    let ext = SimpleExtension::new(eq, limits)?;
    let ff = FunctionField::from(ext);
    Ok(Curve::new(Family::KleinQuartic, ff, None))
}

/// Construct the optimal wild Garcia–Stichtenoth (1996) recursive tower over
/// `F_{r^2}` of height `height >= 1`:
/// `x_{i + 1}^r + x_{i + 1} = x_i^r / (x_i^{r - 1} + 1)`.
///
/// # Errors
///
/// Returns [`Error::InvalidCurveParameters`] if `height == 0`,
/// [`Error::UnsupportedField`] if `F::DEGREE` is odd, or
/// [`Error::ResourceLimit`] if `height` or `r` exceeds `limits`.
pub fn garcia_stichtenoth_wild<F: FieldBuffer>(
    height: usize,
    limits: Limits,
) -> Result<Curve<F>, Error> {
    if height == 0 {
        return Err(Error::InvalidCurveParameters {
            reason: "Garcia-Stichtenoth tower height must be >= 1",
        });
    }
    check_even_degree(
        F::DEGREE,
        "garcia_stichtenoth_wild",
        "GS96 wild tower requires square-order field F_{r^2} (even degree)",
    )?;
    let r = pow_u128_limit(
        u128::from(characteristic::<F>()),
        F::DEGREE / 2,
        "GS96 step degree r",
        limits.max_relative_degree(),
    )?;
    limits.check_relative_degree(r)?;
    limits.check_tower_height(height)?;

    let mut num_c = vec![Elem::<F>::ZERO; r + 1];
    num_c[r] = Elem::<F>::ONE;
    let rhs_num = Polynomial::from_coefficients(&num_c)?;

    let mut den_c = vec![Elem::<F>::ZERO; r];
    den_c[0] = Elem::<F>::ONE;
    den_c[r - 1] = Elem::<F>::ONE;
    let rhs_den = Polynomial::from_coefficients(&den_c)?;

    let step = TowerStep::artin_schreier(r, rhs_num, rhs_den)?;
    let steps = vec![step; height];
    let tower = RecursiveTower::new(steps, limits)?;
    let ff = FunctionField::from(tower);
    let pole = ff.infinite_places().first().and_then(Place::as_rational);
    Ok(Curve::new(Family::GarciaStichtenothWild, ff, pole))
}

/// Construct the tame Garcia–Stichtenoth recursive quadratic tower in odd
/// characteristic of height `height >= 1`:
/// `x_{i + 1}^2 = (x_i^2 + 1) / (2 * x_i)`.
///
/// # Errors
///
/// Returns [`Error::InvalidCurveParameters`] if `height == 0`,
/// [`Error::UnsupportedField`] in characteristic `2`, or
/// [`Error::ResourceLimit`] if `height` exceeds `limits`.
pub fn garcia_stichtenoth_tame<F: FieldBuffer>(
    height: usize,
    limits: Limits,
) -> Result<Curve<F>, Error> {
    if height == 0 {
        return Err(Error::InvalidCurveParameters {
            reason: "Garcia-Stichtenoth tame tower height must be >= 1",
        });
    }
    check_char_ne(
        characteristic::<F>(),
        2,
        "garcia_stichtenoth_tame",
        "quadratic tame tower requires odd characteristic (char != 2)",
    )?;
    limits.check_tower_height(height)?;

    let two = elem_from_usize::<F>(2);
    let rhs_num =
        Polynomial::from_coefficients(&[Elem::<F>::ONE, Elem::<F>::ZERO, Elem::<F>::ONE])?;
    let rhs_den = Polynomial::from_coefficients(&[Elem::<F>::ZERO, two])?;
    let step = TowerStep::kummer(2, rhs_num, rhs_den)?;
    let steps = vec![step; height];
    let tower = RecursiveTower::new(steps, limits)?;
    let ff = FunctionField::from(tower);
    let pole = ff.infinite_places().first().and_then(Place::as_rational);
    Ok(Curve::new(Family::GarciaStichtenothTame, ff, pole))
}

fn is_affine_smooth<F: FieldBuffer>(
    eq: &BivariatePolynomial<F>,
    limits: Limits,
) -> Result<bool, Error> {
    let mut terms = Vec::new();
    for (j, row) in eq.y_coefficients().iter().enumerate() {
        let Some(dx) = row.degree() else {
            continue;
        };
        for i in 0..=dx {
            let c = row.coefficient(i);
            if !c.is_zero() {
                terms.push(Term {
                    exponents: MultiIndex::new([i, j]),
                    coefficient: c,
                });
            }
        }
    }
    let f = SparsePolynomial::<F, 2>::from_terms(terms);
    let fx = SparsePolynomial::<F, 2>::from_terms(
        f.terms()
            .iter()
            .filter_map(|t| {
                let ex = t.exponents.exponents()[0];
                if ex == 0 {
                    return None;
                }
                let c = t.coefficient.mul(elem_from_usize::<F>(ex));
                (!c.is_zero()).then_some(Term {
                    exponents: MultiIndex::new([ex - 1, t.exponents.exponents()[1]]),
                    coefficient: c,
                })
            })
            .collect(),
    );
    let fy = SparsePolynomial::<F, 2>::from_terms(
        f.terms()
            .iter()
            .filter_map(|t| {
                let ey = t.exponents.exponents()[1];
                if ey == 0 {
                    return None;
                }
                let c = t.coefficient.mul(elem_from_usize::<F>(ey));
                (!c.is_zero()).then_some(Term {
                    exponents: MultiIndex::new([t.exponents.exponents()[0], ey - 1]),
                    coefficient: c,
                })
            })
            .collect(),
    );
    let od_limits = limits.to_order_domain().with_max_relations(256);
    let gb = GroebnerBasis::from_generators(MonomialOrder::GradedLex, &[f, fx, fy], od_limits)?;
    Ok(gb.is_unit())
}

fn check_even_degree(deg: u32, family: &'static str, reason: &'static str) -> Result<(), Error> {
    if !deg.is_multiple_of(2) {
        return Err(Error::UnsupportedField { family, reason });
    }
    Ok(())
}

fn check_char_ne(
    p: u64,
    forbidden: u64,
    family: &'static str,
    reason: &'static str,
) -> Result<(), Error> {
    if p == forbidden {
        return Err(Error::UnsupportedField { family, reason });
    }
    Ok(())
}

fn check_suzuki_field(p: u64, deg: u32) -> Result<u32, Error> {
    if p != 2 || deg < 3 || deg.is_multiple_of(2) {
        return Err(Error::UnsupportedField {
            family: "suzuki",
            reason: "Suzuki curve requires binary field F_{2^{2m+1}} with m >= 1",
        });
    }
    Ok((deg - 1) / 2)
}

fn check_norm_trace_params(deg: u32, r: usize) -> Result<(u32, u32), Error> {
    if r < 2 {
        return Err(Error::InvalidCurveParameters {
            reason: "Norm-Trace curve requires extension degree r >= 2",
        });
    }
    let r_u32 = u32::try_from(r).map_err(|_| Error::InvalidCurveParameters {
        reason: "Norm-Trace r exceeds u32",
    })?;
    if !deg.is_multiple_of(r_u32) {
        return Err(Error::UnsupportedField {
            family: "norm_trace",
            reason: "field degree must be divisible by r for F_{q^r}",
        });
    }
    Ok((r_u32, deg / r_u32))
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn is_power_of(mut val: u64, base: u64) -> bool {
    if val < 1 || base < 2 {
        return false;
    }
    while val > 1 {
        if !val.is_multiple_of(base) {
            return false;
        }
        val /= base;
    }
    true
}
