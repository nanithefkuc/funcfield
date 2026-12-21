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

#[test]
fn single_vector_rr_flags_higher_degree_anchors_and_repeated_coord_solves() {
    let limits = Limits::default();

    // 1. RationalField: finite degree-1 and degree-2 anchors, 1-vector L(0),
    //    higher-degree anchor multi-vector group, and repeated coordinates_of.
    let rf = RationalField::<Gf4>::new().expect("rf");
    let rff = FunctionField::from(rf);
    let p_zero = rff.places_above_x(Elem::<Gf4>::ZERO).expect("x=0")[0].clone();
    // Irreducible quadratic over GF(4): x^2 + x + alpha where alpha is generator.
    let alpha = Elem::<Gf4>::from_index(2).expect("alpha");
    let quad =
        poly_ring::poly::Polynomial::<Gf4>::from_coefficients(&[alpha, Elem::ONE, Elem::ONE])
            .expect("x^2+x+a");
    let p_deg2 = rff.places_over(&quad, limits).expect("deg2")[0].clone();
    assert_eq!(p_deg2.degree(), 2);

    for div in [
        Divisor::from_place(p_zero.clone(), 0),
        Divisor::from_place(p_zero.clone(), 3),
        Divisor::from_place(p_deg2.clone(), 1),
        Divisor::from_place(p_deg2.clone(), 3),
    ] {
        let sp = rff.riemann_roch_space(&div, limits).expect("rat L(G)");
        let expected_dim = usize::try_from(div.degree().expect("deg") + 1).expect("dim");
        assert_eq!(sp.dimension(), expected_dim);
        for (idx, b) in sp.basis().iter().enumerate() {
            let coords = sp
                .coordinates_of(b)
                .expect("ok")
                .expect("basis element in space");
            assert_eq!(coords.as_slice()[idx], Elem::<Gf4>::ONE);
            assert_eq!(sp.reconstruct(&coords).expect("recon"), *b);
        }
        assert_eq!(
            sp.coordinates_of(&rff.zero().expect("0"))
                .expect("ok")
                .expect("0 in space")
                .as_slice(),
            vec![Elem::<Gf4>::ZERO; sp.dimension()].as_slice()
        );
        // Non-member with wrong denominator.
        let one = rff.one().expect("1");
        let x_minus_1 = rff
            .x()
            .expect("x")
            .sub(&rff.constant(Elem::<Gf4>::ONE).expect("1"))
            .expect("x-1");
        let outside = one.div(&x_minus_1).expect("1/(x-1)");
        assert_eq!(sp.coordinates_of(&outside).expect("ok"), None);
    }

    // 2. SimpleExtension: finite degree-1 (non-x=0 so LocalPrimeCache uses ModulusPlan),
    //    finite x=0 (is_var fast path), and higher-degree anchor (group.len() > 1).
    let h4 = hermitian::<Gf4>(limits).expect("H(GF4)").into_field();
    let p_h_zero = h4.places_above_x(Elem::<Gf4>::ZERO).expect("x=0")[0].clone();
    let p_h_one = h4.places_above_x(Elem::<Gf4>::ONE).expect("x=1")[0].clone();
    let p_h_inf = h4.infinite_places()[0].clone();
    let p_h_deg2 = h4.places_over(&quad, limits).expect("h4 deg2")[0].clone();

    for div in [
        Divisor::from_place(p_h_inf.clone(), 0),
        Divisor::from_place(p_h_zero.clone(), 0),
        Divisor::from_place(p_h_zero.clone(), 4),
        Divisor::from_place(p_h_one.clone(), 5),
        Divisor::from_place(p_h_deg2.clone(), 2),
        Divisor::from_terms(&h4, [(p_h_one.clone(), 4), (p_h_inf.clone(), 2)]).expect("mixed"),
    ] {
        let sp = h4.riemann_roch_space(&div, limits).expect("H(GF4) L(G)");
        // Query coordinates_of repeatedly across all basis elements, combinations,
        // and non-members to exercise cached Ple<F> reuse and inconsistent RHS.
        let mut combo = sp.field().zero().expect("0");
        let mut expected = vec![Elem::<Gf4>::ZERO; sp.dimension()];
        for (i, b) in sp.basis().iter().enumerate() {
            let c = Elem::<Gf4>::from_index((i % 3 + 1) as u128).expect("c");
            expected[i] = c;
            combo = combo.add(&b.scale(c)).expect("add");
            let back = sp.coordinates_of(b).expect("ok").expect("member");
            assert_eq!(back.as_slice()[i], Elem::<Gf4>::ONE);
        }
        let combo_coords = sp
            .coordinates_of(&combo)
            .expect("ok")
            .expect("combo in L(G)");
        assert_eq!(combo_coords.as_slice(), expected.as_slice());

        // Non-member with matching denominator (1) but too large x-degree -> Ple inconsistent.
        let x5 = h4.x().expect("x").pow(5).expect("x^5");
        assert_eq!(sp.coordinates_of(&x5).expect("ok"), None);
    }

    // 3. Elliptic curve over F5: verify non-member with matching denominator
    //    and degree bound strictly outside L(2 P_inf) is rejected by Ple::solve_into.
    let k5 = klein_quartic::<Fp5>(limits)
        .expect("Klein(F5)")
        .into_field();
    let k5_inf0 = k5.infinite_places()[0].clone();
    let k5_l0 = k5
        .riemann_roch_space(&Divisor::from_place(k5_inf0.clone(), 0), limits)
        .expect("L(0)");
    assert_eq!(k5_l0.dimension(), 1);
    let k5_l5 = k5
        .riemann_roch_space(&Divisor::from_place(k5_inf0, 5), limits)
        .expect("L(5 P_inf0)");
    let k5_b = k5_l5.basis()[0].clone();
    assert_eq!(
        k5_l5
            .coordinates_of(&k5_b)
            .expect("ok")
            .expect("in")
            .as_slice()[0],
        Elem::<Fp5>::ONE
    );
    let k5_y = k5.as_simple().expect("simple").y().expect("y");
    let k5_x = k5.x().expect("x");
    // x has pole at both infinite places; not in L(0).
    assert_eq!(k5_l0.coordinates_of(&k5_x).expect("ok"), None);
    assert_eq!(k5_l0.coordinates_of(&k5_y).expect("ok"), None);

    // Extra coverage for RationalField / SimpleExtension Debug, equality, zero, and constant paths.
    assert!(format!("{rff:?}").contains("Rational"));
    assert!(format!("{h4:?}").contains("Simple"));
    let r_one = rff.one().expect("1");
    let r_zero = rff.zero().expect("0");
    assert!(r_one.same_field(&r_zero));
    assert!(r_one.is_one());
    assert_eq!(r_one.as_constant(), Some(Elem::<Gf4>::ONE));
    assert_eq!(
        r_zero.valuation(&p_zero).expect("v"),
        funcfield::place::Valuation::Infinity
    );
    assert_eq!(
        r_zero
            .evaluate(&p_zero)
            .expect("ev")
            .into_finite()
            .unwrap()
            .as_base(),
        Some(Elem::<Gf4>::ZERO)
    );
    let r_inf = rff.infinite_places()[0].clone();
    assert_eq!(
        r_one
            .div(&rff.x().expect("x"))
            .expect("1/x")
            .evaluate(&r_inf)
            .expect("ev")
            .into_finite()
            .unwrap()
            .as_base(),
        Some(Elem::<Gf4>::ZERO)
    );
    assert_eq!(
        rff.x()
            .expect("x")
            .evaluate(&p_zero)
            .expect("ev")
            .into_finite()
            .unwrap()
            .as_base(),
        Some(Elem::<Gf4>::ZERO)
    );
    assert_eq!(
        rff.x()
            .expect("x")
            .evaluate(&p_deg2)
            .expect("ev")
            .into_finite()
            .unwrap()
            .as_base(),
        None
    );
    let p_zero_rat = p_zero.clone().try_into_rational().expect("rat");
    let p_zero_param = rff.canonical_parameter(&p_zero_rat).expect("param");
    let mut ws = funcfield::place::ExpansionWorkspace::<Gf4>::new();
    let mut empty_win = [];
    r_one
        .expand_window_into(&p_zero_param, 2, 2, &mut ws, &mut empty_win)
        .expect("empty window");
    let _ = r_zero.expand(&p_zero_param, 2).expect("zero expand");
    let _ = rff
        .x()
        .expect("x")
        .expand(&p_zero_param, 0)
        .expect("cutoff below valuation");
    let p_inf_rat = r_inf.try_into_rational().expect("inf rat");
    let p_inf_param = rff.canonical_parameter(&p_inf_rat).expect("inf param");
    let _ = r_one.expand(&p_inf_param, 0).expect("inf cutoff below v");
    assert_eq!(r_one, r_one);
    assert_ne!(r_one, h4.one().expect("1"));
}
