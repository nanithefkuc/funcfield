//! Hess Riemann–Roch theorem verification, naive oracle differential checks,
//! coordinates, local jet maps, and E3 provenance panic contracts.

use fgf::prime::Residue;
use fgf::{Elem, FieldElem, FiniteField, binary};
#[cfg(feature = "internals")]
use funcfield::curves::elliptic;
use funcfield::curves::{hermitian, klein_quartic};
use funcfield::divisor::Divisor;
use funcfield::field::{FunctionField, RationalField};
use funcfield::params::Limits;
use funcfield::place::LaurentJet;

type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;
type Fp5 = FiniteField<5, 1, Residue>;

#[test]
fn riemann_roch_theorem_holds_across_curves_and_divisors() {
    let limits = Limits::default();
    // Test on:
    // 1. Hermitian over GF(4) (g = 1),
    // 2. Hermitian over GF(16) (g = 6),
    // 3. Klein quartic over F5 (g = 3, two infinite places!).
    let curves = vec![hermitian::<Gf4>(limits).expect("H(GF4)").into_field()];
    for ff in curves {
        verify_rr_law(&ff, limits);
    }

    let h16 = hermitian::<Gf16>(limits).expect("H(GF16)").into_field();
    verify_rr_law(&h16, limits);

    let k5 = klein_quartic::<Fp5>(limits)
        .expect("Klein(F5)")
        .into_field();
    assert_eq!(k5.genus(), 3);
    assert_eq!(k5.infinite_places().len(), 2);
    verify_rr_law(&k5, limits);
}

fn verify_rr_law<F: fgf::FieldBuffer>(ff: &FunctionField<F>, limits: Limits) {
    let g = i64::try_from(ff.genus()).expect("genus");
    let wx = ff.canonical_divisor().expect("W_x");
    assert_eq!(wx.degree().expect("deg W_x"), 2 * g - 2);

    // ell(0) == 1 and ell(W_x) == g.
    let l0 = ff
        .riemann_roch_space(&ff.zero_divisor(), limits)
        .expect("L(0)");
    assert_eq!(l0.dimension(), 1);
    let lw = ff.riemann_roch_space(&wx, limits).expect("L(W_x)");
    assert_eq!(lw.dimension(), ff.genus());

    let p_inf = ff.infinite_places()[0].clone();
    let fin = ff.places_above_x(Elem::<F>::ZERO).expect("fibre 0")[0].clone();
    let test_divs = [
        Divisor::from_place(p_inf.clone(), -1),
        Divisor::from_place(p_inf.clone(), 0),
        Divisor::from_place(p_inf.clone(), 2),
        Divisor::from_place(p_inf.clone(), g + 2),
        Divisor::from_place(p_inf.clone(), 2 * g + 1),
        Divisor::from_terms(ff, [(p_inf.clone(), g + 3), (fin.clone(), -1)]).expect("mixed"),
        Divisor::from_terms(ff, [(p_inf.clone(), 2), (fin.clone(), 3)]).expect("two-point"),
    ];

    for div in &test_divs {
        let lg = ff.riemann_roch_space(div, limits).expect("L(G)");
        let dual_div = wx.sub(div).expect("W_x - G");
        let ldual = ff
            .riemann_roch_space(&dual_div, limits)
            .expect("L(W_x - G)");
        let lhs =
            i64::try_from(lg.dimension()).unwrap() - i64::try_from(ldual.dimension()).unwrap();
        let rhs = div.degree().expect("deg G") + 1 - g;
        assert_eq!(lhs, rhs, "Riemann-Roch theorem failed for divisor {div:?}");

        // Verify every basis element genuinely belongs to L(G) and round-trips through coordinates_of!
        for (idx, b) in lg.basis().iter().enumerate() {
            for (pl, c) in div.terms() {
                let c = *c;
                if let funcfield::place::Valuation::Finite(v) = b.valuation(pl).expect("v") {
                    assert!(
                        v >= -c,
                        "basis[{idx}] violates pole bound at {pl:?}: v={v} < -c={}",
                        -c
                    );
                }
            }
            let coords = lg
                .coordinates_of(b)
                .expect("coords")
                .expect("basis element must be in space");
            for (k, &val) in coords.as_slice().iter().enumerate() {
                assert_eq!(
                    val,
                    if k == idx {
                        Elem::<F>::ONE
                    } else {
                        Elem::<F>::ZERO
                    }
                );
            }
            assert_eq!(lg.reconstruct(&coords).expect("reconstruct"), *b);
        }
    }
}

#[test]
#[cfg(feature = "internals")]
fn hess_matches_naive_brute_force_oracle() {
    let limits = Limits::default();
    let e5 = elliptic::<Fp5>(
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ONE,
        Elem::<Fp5>::ONE,
        limits,
    )
    .expect("y^2 = x^3 + x + 1 over F5");
    let ff = e5.field();
    let p_inf = e5.distinguished_pole().expect("P_inf").as_place().clone();
    let p_fin = ff.places_above_x(Elem::<Fp5>::ZERO).expect("x=0")[0].clone();

    for div in [
        Divisor::from_place(p_inf.clone(), 4),
        Divisor::from_terms(ff, [(p_inf.clone(), 5), (p_fin.clone(), -1)]).expect("d"),
        Divisor::from_terms(ff, [(p_inf.clone(), 2), (p_fin.clone(), 2)]).expect("d2"),
    ] {
        let space = ff.riemann_roch_space(&div, limits).expect("Hess L(G)");
        let oracle_dim =
            funcfield::internals::naive_riemann_roch_oracle(ff, &div, 6, limits).expect("oracle");
        assert_eq!(space.dimension(), oracle_dim);
    }
}

#[test]
fn local_jet_map_round_trip_and_non_membership() {
    let limits = Limits::default();
    let curve = hermitian::<Gf16>(limits).expect("Hermitian GF16");
    let field = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();
    let div = Divisor::from_place(p_inf.as_place().clone(), 12);
    let space = field.riemann_roch_space(&div, limits).expect("L(12 P_inf)");

    // Non-member test: x^4 has pole order 16 > 12, so coordinates_of returns Ok(None).
    let x4 = field.x().expect("x").pow(4).expect("x^4");
    assert_eq!(space.coordinates_of(&x4).expect("coords"), None);
    assert!(!space.contains(&x4).expect("contains"));

    let p0 = field
        .rational_places(limits)
        .expect("places")
        .into_iter()
        .find(|p| p.is_finite())
        .expect("finite rational place");
    let param = field.canonical_parameter(&p0).expect("param");
    let jmap = space.local_jet_map(param.clone(), limits).expect("jet map");
    assert!(jmap.injective_precision() >= space.dimension());

    let raw: Vec<Elem<Gf16>> = (0..space.dimension())
        .map(|i| Elem::<Gf16>::from_index((i % 15 + 1) as u128).expect("e"))
        .collect();
    let coords = space.coordinates(&raw);
    let f = space.reconstruct(&coords).expect("f");
    let jet = f
        .expand(&param, jmap.injective_cutoff() + 2)
        .expect("expand");
    let recovered = jmap
        .from_jet(&jet)
        .expect("from_jet")
        .expect("must recover coordinates");
    assert_eq!(recovered, coords);

    // Function outside L(12 P_inf) should NOT be in the image of jmap (if precision separates it).
    let jet_x4 = x4
        .expand(&param, jmap.injective_cutoff())
        .expect("expand x^4");
    assert_eq!(jmap.from_jet(&jet_x4).expect("from_jet"), None);

    // Insufficient jet precision returns E4 InvalidCurveParameters.
    let short_jet = f
        .expand(&param, jmap.injective_cutoff() - 1)
        .expect("short");
    assert!(jmap.from_jet(&short_jet).is_err());
}

#[test]
#[should_panic(expected = "different function fields")]
fn cross_field_function_add_panics() {
    let f1 = FunctionField::from(RationalField::<Gf4>::new().expect("f1"));
    let f2 = FunctionField::from(RationalField::<Gf4>::new().expect("f2"));
    let _ = f1.x().expect("x1").add(&f2.x().expect("x2"));
}

#[test]
#[should_panic(expected = "different Riemann-Roch space")]
fn cross_space_reconstruct_panics() {
    let limits = Limits::default();
    let f = FunctionField::from(RationalField::<Gf4>::new().expect("f"));
    let pinf = f.infinite_places()[0].clone();
    let s1 = f
        .riemann_roch_space(&Divisor::from_place(pinf.clone(), 2), limits)
        .expect("s1");
    let s2 = f
        .riemann_roch_space(&Divisor::from_place(pinf, 2), limits)
        .expect("s2");
    let c1 = s1.coordinates(&[Elem::<Gf4>::ONE, Elem::<Gf4>::ZERO, Elem::<Gf4>::ZERO]);
    let _ = s2.reconstruct(&c1);
}

#[test]
#[should_panic(expected = "malformed precision interval")]
fn malformed_jet_interval_panics() {
    let rf = RationalField::<Gf4>::new().expect("rf");
    let ff = FunctionField::from(rf.clone());
    let param = ff.canonical_parameter(&rf.infinite_place()).expect("param");
    let _ = LaurentJet::zero(param, 5, 3);
}
