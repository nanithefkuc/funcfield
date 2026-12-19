//! OnePointBasis tests: Weierstrass semigroups, Apéry multiplication via
//! `order-domain::semigroup::SemigroupAlgebra`, Hermitian and Suzuki
//! (`Gamma = <8, 10, 12, 13>`, `z = x^5 + y^4`), EvaluationTable export, and
//! vanishing ideal Popov bases (`polymat`).

use fgf::{Elem, FiniteField, binary};
use funcfield::curves::{hermitian, suzuki};
use funcfield::divisor::Divisor;
use funcfield::params::Limits;
use funcfield::place::Valuation;

type Gf8 = FiniteField<2, 3, binary::Polynomial<0b1011>>;
type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;

#[test]
fn one_point_basis_hermitian_gf16_order_domain_round_trip() {
    let limits = Limits::default();
    let curve = hermitian::<Gf16>(limits).expect("Hermitian GF(16)");
    let ff = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();

    let op = ff
        .one_point_basis(p_inf.clone(), 16, limits)
        .expect("OnePointBasis(16 P_inf)");
    // Hermitian over GF(16) has Weierstrass semigroup <4, 5> (multiplicity 4, genus 6).
    let sg = op.semigroup();
    assert_eq!(sg.multiplicity(), 4);
    assert_eq!(sg.apery_set(), &[0, 5, 10, 15]);
    assert_eq!(op.apery_basis().len(), op.space().dimension());
    assert_eq!(op.apery_basis().len(), 11); // 16 + 1 - 6 = 11

    // Verify SemigroupAlgebra multiplication matches exact Function::mul!
    let alg = op.to_semigroup_algebra();
    let basis = op.apery_basis();
    for i in 0..5 {
        for j in i..5 {
            if sg.nongap(i) + sg.nongap(j) > 16 {
                continue;
            }
            let exact_prod = basis[i].mul(&basis[j]).expect("exact mul");
            let terms = alg.multiply_basis(i, j).expect("apery alg mul");
            let mut recon = ff.zero().expect("0");
            for (idx, coeff) in terms {
                recon = recon.add(&basis[idx].scale(coeff)).expect("acc");
            }
            assert_eq!(
                exact_prod, recon,
                "SemigroupAlgebra product disagreed with exact Function::mul at ({i}, {j})"
            );
        }
    }

    // Verify EvaluationTable export agrees with direct evaluation.
    let fin_places: Vec<_> = ff
        .rational_places(limits)
        .expect("places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    let table = op
        .to_evaluation_table(&fin_places, limits)
        .expect("EvaluationTable");
    assert_eq!(table.basis_count(), basis.len());
    assert_eq!(table.point_count(), 64);
    for (b_idx, phi) in basis.iter().enumerate() {
        for (p_idx, pl) in fin_places.iter().enumerate() {
            let direct = phi
                .evaluate_rational(pl)
                .expect("eval")
                .into_finite()
                .expect("fin");
            assert_eq!(table.eval_at(b_idx, p_idx), direct);
        }
    }

    // Verify vanishing_ideal_basis returns a Popov m_1 x m_1 PolynomialMatrix
    // whose rows all vanish identically on the supplied places!
    let subset = &fin_places[..10];
    let van = op
        .vanishing_ideal_basis(subset)
        .expect("vanishing ideal basis");
    assert_eq!(van.shape(), (4, 4));
    let m1 = sg.multiplicity();
    let poly_shifts: Vec<usize> = sg.apery_set().iter().map(|&a| a / m1).collect();
    assert!(
        van.is_popov(&poly_shifts),
        "vanishing ideal basis must be shifted Popov"
    );

    let a_fn = op.module_variable();
    for row_idx in 0..m1 {
        // Reconstruct global function sum_r van[row_idx, r](a) * psi_r.
        let mut g = ff.zero().expect("0");
        for r in 0..m1 {
            let poly = van.entry(row_idx, r).expect("entry");
            if poly.is_zero() {
                continue;
            }
            let deg = poly.degree().unwrap_or(0);
            let mut acc = ff.constant(poly.coefficient(deg)).expect("c");
            for k in (0..deg).rev() {
                acc = acc.mul(a_fn).expect("*a");
                let c = poly.coefficient(k);
                if !c.is_zero() {
                    acc = acc.add(&ff.constant(c).expect("c")).expect("+c");
                }
            }
            let term = acc.mul(op.apery_generator(r)).expect("*psi_r");
            g = g.add(&term).expect("+term");
        }
        for pl in subset {
            let val = g
                .evaluate_rational(pl)
                .expect("eval")
                .into_finite()
                .expect("fin");
            assert_eq!(
                val,
                Elem::<Gf16>::ZERO,
                "vanishing ideal generator row {row_idx} did not vanish at {pl:?}"
            );
        }
    }
}

#[test]
fn suzuki_gf8_semigroup_and_auxiliary_generator_z() {
    let limits = Limits::default();
    let curve = suzuki::<Gf8>(limits).expect("Suzuki GF(8)");
    let ff = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();

    // Verify z = x^5 + y^4 has exact pole order 12 at P_inf (outside <8, 10>!).
    let x = ff.x().expect("x");
    let y = ff.as_simple().expect("simple").y().expect("y");
    let z = x
        .pow(5)
        .expect("x^5")
        .add(&y.pow(4).expect("y^4"))
        .expect("x^5 + y^4");
    assert_eq!(
        x.valuation(p_inf.as_place()).expect("v(x)"),
        Valuation::Finite(-8)
    );
    assert_eq!(
        y.valuation(p_inf.as_place()).expect("v(y)"),
        Valuation::Finite(-10)
    );
    assert_eq!(
        z.valuation(p_inf.as_place()).expect("v(z)"),
        Valuation::Finite(-12)
    );

    // Also w = x*y^4 + z^2? Check pole order 13: w = x^2 * z + y^5? Wait:
    // On Suzuki q=8, q0=2: w = x * y^2 * ... actually w = x * z + y^... no,
    // v(x) = -8, v(y) = -10, v(z) = -12, v(w) = -13 where w = y * z + x^3 * ...
    // Let's verify L(13 P_inf) has exact pole orders [0, 8, 10, 12, 13]!
    let div13 = Divisor::from_place(p_inf.as_place().clone(), 13);
    let sp13 = ff.riemann_roch_space(&div13, limits).expect("L(13 P_inf)");
    assert_eq!(sp13.pole_orders(), &[0, 8, 10, 12, 13]);
    assert!(sp13.contains(&z).expect("z in L(13 P_inf)"));
    assert_eq!(
        sp13.basis_function(3),
        &z,
        "ambient flag RREF must produce canonical polynomial combination z = x^5 + y^4 at pole order 12"
    );

    // OnePointBasis discovers the exact Suzuki semigroup <8, 10, 12, 13>!
    let op = ff
        .one_point_basis(p_inf, 28, limits)
        .expect("Suzuki OnePointBasis");
    let sg = op.semigroup();
    assert_eq!(sg.multiplicity(), 8);
    // Exact minimal generators of Suzuki GF(8) Weierstrass semigroup are {8, 10, 12, 13}!
    assert_eq!(sg.generators(), &[8, 10, 12, 13]);
    // Verify canonical-to-apery and apery-to-canonical matrices are exact inverses.
    let m = op.apery_to_canonical_matrix();
    let m_inv = op.canonical_to_apery_matrix();
    let d = op.space().dimension();
    let mut prod = gfm::dense::Matrix::<Gf8>::zeros(d, d).expect("zeros");
    gfm::dense::mul_into(&mut prod, m, m_inv);
    for i in 0..d {
        for j in 0..d {
            assert_eq!(
                prod.get(i, j),
                if i == j {
                    Elem::<Gf8>::ONE
                } else {
                    Elem::<Gf8>::ZERO
                }
            );
        }
    }
}
