//! Differentials, wild-exact canonical divisors, higher-degree local vs traced
//! residues, Cauchy Residue Theorem, and SimplePoleDifferential witnesses.

use fgf::prime::Residue;
use fgf::{Elem, FieldElem, FiniteField, binary};
use funcfield::curves::{elliptic, hermitian, klein_quartic};
use funcfield::differential::SimplePoleDifferential;
use funcfield::divisor::Divisor;
use funcfield::field::{FunctionField, RationalField};
use funcfield::function::RationalFunction;
use funcfield::params::Limits;
use poly_ring::poly::Polynomial;

type Gf2 = FiniteField<2, 1, Residue>;
type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
type Fp5 = FiniteField<5, 1, Residue>;

fn poly_u64<F: fgf::FieldBuffer>(coeffs: &[u64]) -> Polynomial<F> {
    let elems: Vec<_> = coeffs
        .iter()
        .map(|&v| Elem::<F>::from_residue(v).expect("residue"))
        .collect();
    Polynomial::from_coefficients(&elems).expect("poly")
}

#[test]
fn higher_degree_nonzero_local_residue_with_zero_trace_and_cauchy_theorem() {
    let rf = RationalField::<Gf2>::new().expect("P^1 over GF(2)");
    let ff = FunctionField::from(rf.clone());
    // Irreducible p(x) = x^2 + x + 1 over GF(2) (deg 2).
    let p_irred = poly_u64::<Gf2>(&[1, 1, 1]);
    let p_deg2 = rf.place_over(&p_irred).expect("deg 2 place");
    let pinf = rf.infinite_place();

    // 1. omega_1 = dx / (x^2 + x + 1):
    //    local residue at p_deg2 is 1 / p'(T) = 1 != 0 in GF(4),
    //    while Tr_{GF(4)/GF(2)}(1) = 1 + 1 = 0!
    //    Holomorphic everywhere else (including infinity).
    let inv_p = ff
        .from_rational_function(
            RationalFunction::new(Polynomial::one().unwrap(), p_irred.clone()).unwrap(),
        )
        .expect("1/p");
    let omega1 = ff.differential(inv_p);
    let loc1 = omega1.residue(&p_deg2).expect("local res");
    assert!(
        !loc1.is_zero(),
        "local residue at deg-2 place must be nonzero"
    );
    assert_eq!(loc1.as_base(), Some(Elem::<Gf2>::ONE));
    assert_eq!(
        omega1.residue_trace(&p_deg2).expect("traced res"),
        Elem::<Gf2>::ZERO,
        "trace of 1 in GF(4)/GF(2) must be 0"
    );
    assert_eq!(
        omega1.residue_at_rational(&pinf).expect("res inf"),
        Elem::<Gf2>::ZERO
    );

    // 2. omega_2 = x * dx / (x^2 + x + 1):
    //    local residue at p_deg2 is T (trace = 1), and residue at inf is 1 -> sum = 0!
    let x_over_p = ff
        .from_rational_function(RationalFunction::new(poly_u64::<Gf2>(&[0, 1]), p_irred).unwrap())
        .expect("x/p");
    let omega2 = ff.differential(x_over_p);
    let loc2 = omega2.residue(&p_deg2).expect("local res 2");
    assert!(!loc2.is_zero());
    assert!(
        loc2.as_base().is_none(),
        "residue T lies outside base GF(2)"
    );
    let tr2 = omega2.residue_trace(&p_deg2).expect("trace 2");
    let res_inf2 = omega2.residue_at_rational(&pinf).expect("res inf 2");
    assert_eq!(tr2, Elem::<Gf2>::ONE);
    assert_eq!(res_inf2, Elem::<Gf2>::ONE);
    assert_eq!(tr2.add(res_inf2), Elem::<Gf2>::ZERO);
}

#[test]
fn cauchy_residue_theorem_on_wild_elliptic_hermitian_and_klein_curves() {
    let limits = Limits::default();

    // 1. Wild char-2 elliptic y^2 + y = x^3 over GF(2), differential dx / (x^2 + x + 1):
    //    poles lie above x^2 + x + 1 and possibly infinity.
    let ell = elliptic::<Gf2>(
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ONE,
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ZERO,
        limits,
    )
    .expect("wild char-2 elliptic");
    let ff_e = ell.field();
    let p2 = poly_u64::<Gf2>(&[1, 1, 1]);
    let g_e = ff_e
        .from_rational_function(
            RationalFunction::new(poly_u64::<Gf2>(&[1, 1]), p2.clone()).unwrap(),
        )
        .expect("(x+1)/(x^2+x+1)");
    let omega_e = ff_e.differential(g_e);
    let div_e = omega_e.divisor(limits).expect("div(omega)");
    assert_eq!(div_e.degree().expect("deg"), 0);
    let mut pole_places_e: Vec<_> = div_e
        .terms()
        .iter()
        .filter(|(_, c)| *c < 0)
        .map(|(p, _)| p.clone())
        .collect();
    for pl in ff_e.infinite_places() {
        if !pole_places_e.contains(pl) {
            pole_places_e.push(pl.clone());
        }
    }
    let mut sum_e = Elem::<Gf2>::ZERO;
    for pl in &pole_places_e {
        sum_e = sum_e.add(omega_e.residue_trace(pl).expect("res"));
    }
    assert_eq!(
        sum_e,
        Elem::<Gf2>::ZERO,
        "Cauchy residue theorem on wild char-2 elliptic"
    );

    // 2. Klein quartic y^3 + x^3 y + x = 0 over F5 (g = 3, two infinite places!):
    //    check Omega(0) has dim g = 3 and Cauchy residue theorem for y * dx / (x * (x - 1)).
    let klein = klein_quartic::<Fp5>(limits).expect("Klein over F5");
    let ff_k = klein.field();
    let omega0 = ff_k
        .differential_space(&ff_k.zero_divisor(), limits)
        .expect("Omega(0)");
    assert_eq!(omega0.dimension(), 3);
    for w in omega0.basis() {
        for inf in ff_k.infinite_places() {
            assert_eq!(w.residue_trace(inf).expect("holo res"), Elem::<Fp5>::ZERO);
        }
    }

    let y = ff_k.as_simple().expect("simple").y().expect("y");
    let x = ff_k.x().expect("x");
    let one = ff_k.one().expect("1");
    let denom = x.mul(&x.sub(&one).expect("x-1")).expect("x(x-1)");
    let omega_k = ff_k.differential(y.div(&denom).expect("y/(x(x-1))"));
    let div_k = omega_k.divisor(limits).expect("div(omega_k)");
    assert_eq!(div_k.degree().expect("deg"), 2 * 3 - 2);
    let poles_k: Vec<_> = div_k
        .terms()
        .iter()
        .filter(|(_, c)| *c < 0)
        .map(|(p, _)| p.clone())
        .collect();
    let mut sum_k = Elem::<Fp5>::ZERO;
    for pl in &poles_k {
        sum_k = sum_k.add(omega_k.residue_trace(pl).expect("res"));
    }
    assert_eq!(
        sum_k,
        Elem::<Fp5>::ZERO,
        "Cauchy residue theorem on Klein quartic"
    );
    #[cfg(feature = "internals")]
    assert_eq!(
        funcfield::internals::residue_sum(&omega_k, &poles_k).expect("residue_sum"),
        Elem::<Fp5>::ZERO
    );
}

#[test]
fn simple_pole_differential_hermitian_duality_witness() {
    let limits = Limits::default();
    let curve = hermitian::<Gf4>(limits).expect("Hermitian GF(4)");
    let ff = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();
    let fin_places: Vec<_> = ff
        .rational_places(limits)
        .expect("places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    assert_eq!(fin_places.len(), 8);

    // Fast path on all 8 finite unramified rational places.
    let spd = SimplePoleDifferential::from_rational_places(ff, fin_places.clone(), limits)
        .expect("SPD fast path");
    assert_eq!(spd.places().len(), 8);
    assert_eq!(spd.residues().len(), 8);
    assert_eq!(spd.divisor().degree().expect("deg"), 0);
    for &r in spd.residues() {
        assert!(!r.is_zero());
    }

    // Verify residue pairing orthogonality: for any f in L(2 P_inf) and g in L(W_x + D - 2 P_inf),
    // sum_{P in D} f(P) * g(P) * res_P(eta) == 0 (since f * g * eta has poles only in D)!
    let d_div =
        Divisor::from_terms(ff, fin_places.iter().map(|p| (p.as_place().clone(), 1))).expect("D");
    let g_div = Divisor::from_place(p_inf.as_place().clone(), 3);
    let dual_div = spd
        .divisor()
        .add(&d_div)
        .expect("+D")
        .sub(&g_div)
        .expect("-G");
    let sp_g = ff.riemann_roch_space(&g_div, limits).expect("L(G)");
    let sp_dual = ff.riemann_roch_space(&dual_div, limits).expect("L(H)");

    for f in sp_g.basis() {
        for h in sp_dual.basis() {
            let mut sum = Elem::<Gf4>::ZERO;
            for (p, &res) in spd.places().iter().zip(spd.residues().iter()) {
                let fv = f
                    .evaluate_rational(p)
                    .expect("f(P)")
                    .into_finite()
                    .expect("fin");
                let hv = h
                    .evaluate_rational(p)
                    .expect("h(P)")
                    .into_finite()
                    .expect("fin");
                sum = sum.add(fv.mul(hv).mul(res));
            }
            assert_eq!(
                sum,
                Elem::<Gf4>::ZERO,
                "AG residue duality pairing must vanish identically"
            );
        }
    }

    // Fallback path including the ramified infinite place P_inf.
    let subset_with_inf = vec![fin_places[0].clone(), fin_places[1].clone(), p_inf];
    let spd_inf = SimplePoleDifferential::from_rational_places(ff, subset_with_inf, limits)
        .expect("SPD general fallback with ramified P_inf");
    assert_eq!(spd_inf.places().len(), 3);
    assert!(spd_inf.residues().iter().all(|r| !r.is_zero()));
}
