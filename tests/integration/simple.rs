//! Certification, maximal orders, wild ramification, singular normalization,
//! rational fields, and simple extension arithmetic tests.

use fgf::prime::Residue;
use fgf::{Elem, FieldElem, FiniteField, binary};
use funcfield::divisor::Divisor;
use funcfield::error::Error;
use funcfield::field::{FunctionField, RationalField, SimpleExtension};
use funcfield::function::RationalFunction;
use funcfield::params::Limits;
use funcfield::place::{PlaceValue, Valuation};
use poly_ring::poly::{BivariatePolynomial, Polynomial};

type Gf2 = FiniteField<2, 1, Residue>;
type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
type Fp3 = FiniteField<3, 1, Residue>;
type Fp5 = FiniteField<5, 1, Residue>;

fn poly_u64<F: fgf::FieldBuffer>(coeffs: &[u64]) -> Polynomial<F> {
    let elems: Vec<_> = coeffs
        .iter()
        .map(|&v| Elem::<F>::from_residue(v).expect("residue"))
        .collect();
    Polynomial::from_coefficients(&elems).expect("poly")
}

#[test]
fn rational_field_places_divisors_and_jets() {
    let rf = RationalField::<Fp5>::new().expect("P^1 over F5");
    let ff = FunctionField::from(rf.clone());
    assert_eq!(ff.genus(), 0);
    assert_eq!(ff.extension_degree(), 1);
    assert!(ff.is_rational());
    assert_eq!(ff.as_rational(), Some(rf.clone()));
    assert!(ff.as_simple().is_none());
    assert!(ff.as_tower().is_none());

    let places = ff.rational_places(Limits::default()).expect("6 places");
    assert_eq!(places.len(), 6);
    assert!(places[5].is_infinite());

    let x = ff.x().expect("x");
    let one = ff.one().expect("1");
    let p0 = rf.finite_place(Elem::<Fp5>::ZERO).expect("x=0");
    let p1 = rf.finite_place(Elem::<Fp5>::ONE).expect("x=1");
    let pinf = rf.infinite_place();

    // f = x / (x - 1)
    let f = x.div(&x.sub(&one).expect("x-1")).expect("div");
    assert_eq!(
        f.valuation(p0.as_place()).expect("v0"),
        Valuation::Finite(1)
    );
    assert_eq!(
        f.valuation(p1.as_place()).expect("v1"),
        Valuation::Finite(-1)
    );
    assert_eq!(
        f.valuation(pinf.as_place()).expect("vinf"),
        Valuation::Finite(0)
    );
    assert_eq!(
        f.evaluate_rational(&pinf).expect("eval inf"),
        PlaceValue::Finite(Elem::<Fp5>::ONE)
    );
    assert_eq!(
        f.evaluate_rational(&p1).expect("eval pole"),
        PlaceValue::Pole
    );
    assert!(!f.is_integral().expect("not integral"));
    assert!(x.is_integral().expect("x integral"));
    assert!(f.is_integral_at(p0.as_place()).expect("regular at 0"));
    assert!(!f.is_integral_at(p1.as_place()).expect("pole at 1"));

    let pdiv = f.principal_divisor(Limits::default()).expect("principal");
    assert_eq!(pdiv.degree().expect("deg"), 0);
    assert_eq!(pdiv.coefficient(p0.as_place()), 1);
    assert_eq!(pdiv.coefficient(p1.as_place()), -1);

    // Zero function has ZeroPrincipalDivisor.
    assert_eq!(
        ff.zero().expect("0").principal_divisor(Limits::default()),
        Err(Error::ZeroPrincipalDivisor)
    );

    // Canonical divisor W_x = -2 P_inf.
    let wx = ff.canonical_divisor().expect("W_x");
    assert_eq!(wx.degree().expect("deg"), -2);
    assert_eq!(wx.coefficient(pinf.as_place()), -2);

    // Degree-2 irreducible place x^2 + 2 over F5 (since -2 = 3 is non-square mod 5).
    let irred2 = poly_u64::<Fp5>(&[2, 0, 1]);
    let p_deg2 = rf.place_over(&irred2).expect("deg 2 place");
    assert_eq!(p_deg2.degree(), 2);
    assert!(p_deg2.as_rational().is_none());
    let g = ff
        .from_rational_function(RationalFunction::from_polynomial(irred2.clone()).expect("rf"))
        .expect("g");
    assert_eq!(g.valuation(&p_deg2).expect("v"), Valuation::Finite(1));
    assert_eq!(
        g.principal_divisor(Limits::default())
            .expect("div")
            .degree()
            .expect("deg"),
        0
    );

    // Custom local parameter at p0: u = x + 2 x^2 (v_0(u) == 1).
    let two = Elem::<Fp5>::from_residue(2).expect("2");
    let custom_u = x.add(&x.mul(&x).expect("x^2").scale(two)).expect("u");
    let custom_param = ff.custom_parameter(&p0, &custom_u).expect("custom param");
    assert!(!custom_param.is_canonical());
    // Reject non-uniformizer (x^2 has valuation 2 != 1).
    assert!(matches!(
        ff.custom_parameter(&p0, &x.mul(&x).expect("x^2")),
        Err(Error::InvalidCurveParameters { .. })
    ));
    let jet = custom_u.expand(&custom_param, 4).expect("expand u in u");
    assert_eq!(jet.coefficient(0), Some(Elem::<Fp5>::ZERO));
    assert_eq!(jet.coefficient(1), Some(Elem::<Fp5>::ONE));
    assert_eq!(jet.coefficient(2), Some(Elem::<Fp5>::ZERO));
    assert_eq!(jet.coefficient(3), Some(Elem::<Fp5>::ZERO));
}

#[test]
fn simple_extension_rejects_reducible_constant_ext_and_inseparable() {
    let limits = Limits::default();

    // 1. Reducible separable product: Y(Y - 1) = Y^2 - Y over F5(x).
    let red_eq = BivariatePolynomial::from_y_coefficients(vec![
        Polynomial::zero(),
        poly_u64::<Fp5>(&[4]), // -1
        poly_u64::<Fp5>(&[1]),
    ]);
    assert_eq!(SimpleExtension::new(red_eq, limits), Err(Error::Reducible));

    // 2. Constant-field extension: Y^2 + Y + 1 = 0 over F2(x) (full constants = F4).
    let const_ext = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Gf2>(&[1]),
        poly_u64::<Gf2>(&[1]),
        poly_u64::<Gf2>(&[1]),
    ]);
    assert_eq!(
        SimpleExtension::new(const_ext, limits),
        Err(Error::ConstantFieldExtension { degree: 2 })
    );

    // 3. Inseparable: Y^2 - X over F2(x) and Y^3 - X over F3(x).
    let insep_2 = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Gf2>(&[0, 1]),
        Polynomial::zero(),
        poly_u64::<Gf2>(&[1]),
    ]);
    assert_eq!(
        SimpleExtension::new(insep_2, limits),
        Err(Error::Inseparable)
    );

    let insep_3 = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp3>(&[0, 2]), // -x
        Polynomial::zero(),
        Polynomial::zero(),
        poly_u64::<Fp3>(&[1]),
    ]);
    assert_eq!(
        SimpleExtension::new(insep_3, limits),
        Err(Error::Inseparable)
    );

    // 4. Nonconstant x-content rejected as InvalidPolynomial.
    let bad_content = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[0, 1]),
        poly_u64::<Fp5>(&[0, 1]),
    ]);
    assert!(matches!(
        SimpleExtension::new(bad_content, limits),
        Err(Error::InvalidPolynomial { .. })
    ));
}

#[test]
fn wild_char2_elliptic_and_force_round2_agree() {
    let limits = Limits::default();
    // y^2 + y + x^3 = 0 over GF(2): e_inf = 2, d_inf = 4, g = 1, deg(W_x) = 0!
    let eq = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Gf2>(&[0, 0, 0, 1]),
        poly_u64::<Gf2>(&[1]),
        poly_u64::<Gf2>(&[1]),
    ]);
    let ext = SimpleExtension::new(eq.clone(), limits).expect("wild char-2 elliptic");
    assert_eq!(ext.genus(), 1);
    assert_eq!(ext.degree(), 2);

    let ff = FunctionField::from(ext.clone());
    assert_eq!(ff.infinite_places().len(), 1);
    let pinf = &ff.infinite_places()[0];
    assert_eq!(pinf.degree(), 1);
    assert_eq!(pinf.ramification_index(), 2);
    assert_eq!(pinf.different_exponent(), 4);

    let wx = ff.canonical_divisor().expect("W_x");
    assert_eq!(wx.degree().expect("deg W_x"), 0);
    assert!(wx.is_zero(), "W_x = (4 - 2*2) P_inf = 0");

    // Verify y^2 + y == x^3 in global arithmetic and check valuations at P_inf.
    let x = ff.x().expect("x");
    let y = ext.y().expect("y");
    let lhs = y.mul(&y).expect("y^2").add(&y).expect("y^2+y");
    let rhs = x.pow(3).expect("x^3");
    assert_eq!(lhs, rhs);
    assert_eq!(x.valuation(pinf).expect("v(x)"), Valuation::Finite(-2));
    assert_eq!(y.valuation(pinf).expect("v(y)"), Valuation::Finite(-3));
    assert_eq!(
        y.principal_divisor(limits)
            .expect("(y)")
            .degree()
            .expect("deg"),
        0
    );

    #[cfg(feature = "internals")]
    {
        let forced = funcfield::internals::force_round2_simple(eq, limits).expect("forced Round-2");
        assert_eq!(forced.genus(), 1);
        let basis = funcfield::internals::integral_basis_simple(&forced).expect("int basis");
        assert_eq!(basis.len(), 2);
        for b in &basis {
            assert!(b.is_integral().expect("integral"));
        }
    }
}

#[test]
fn singular_nodal_cubic_normalizes_to_genus_zero_with_two_branches() {
    let limits = Limits::default();
    // Singular nodal cubic: y^2 - x^2(x + 1) = y^2 - x^3 - x^2 = 0 over F5.
    // Smooth projective normalization has g = 0 and TWO rational branches over x = 0
    // (corresponding to t = y/x = +1 and -1), and y/x lies in the maximal order O_K!
    let eq = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[0, 0, 4, 4]), // -(x^2 + x^3)
        Polynomial::zero(),
        poly_u64::<Fp5>(&[1]),
    ]);
    let ext = SimpleExtension::new(eq, limits).expect("normalize nodal cubic");
    assert_eq!(ext.genus(), 0);

    let ff = FunctionField::from(ext.clone());
    let fibre0 = ff.places_above_x(Elem::<Fp5>::ZERO).expect("fibre over 0");
    assert_eq!(
        fibre0.len(),
        2,
        "node resolves into two distinct places over x = 0"
    );
    assert_eq!(fibre0[0].degree(), 1);
    assert_eq!(fibre0[1].degree(), 1);

    let x = ff.x().expect("x");
    let y = ext.y().expect("y");
    let t = y.div(&x).expect("y/x");
    assert!(
        t.is_integral()
            .expect("y/x is integral in normalization O_K")
    );
    let v0 = t
        .evaluate_rational(&fibre0[0].as_rational().expect("rat"))
        .expect("t(P_0)")
        .into_finite()
        .expect("finite");
    let v1 = t
        .evaluate_rational(&fibre0[1].as_rational().expect("rat"))
        .expect("t(P_1)")
        .into_finite()
        .expect("finite");
    assert_ne!(v0, v1, "branches take opposite signs +/- 1");
    assert_eq!(v0.mul(v0), Elem::<Fp5>::ONE);
    assert_eq!(v1.mul(v1), Elem::<Fp5>::ONE);
}

#[test]
fn non_monic_equation_and_pointless_curve_over_gf2() {
    let limits = Limits::default();
    // 1. Non-monic defining equation: (x + 1) y^2 + y + x^2 + 1 = 0 over F5.
    let non_monic = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[1, 0, 1]),
        poly_u64::<Fp5>(&[1]),
        poly_u64::<Fp5>(&[1, 1]),
    ]);
    let ext = SimpleExtension::new(non_monic, limits).expect("non-monic simple ext");
    let ff = FunctionField::from(ext.clone());
    let x = ff.x().expect("x");
    let y = ext.y().expect("y");
    let one = ff.one().expect("1");
    // Verify exact defining relation in user coordinates!
    let check = x
        .add(&one)
        .expect("x+1")
        .mul(&y.mul(&y).expect("y^2"))
        .expect("(x+1)y^2")
        .add(&y)
        .expect("+y")
        .add(&x.mul(&x).expect("x^2"))
        .expect("+x^2")
        .add(&one)
        .expect("+1");
    assert!(check.is_zero());

    // 2. Geometrically integral curve over GF(2) with ZERO rational places:
    // y^2 + (x^3 + x + 1) y + (x^6 + x^5 + x^4 + x^2 + 1) = 0.
    let pointless = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Gf2>(&[1, 0, 1, 0, 1, 1, 1]),
        poly_u64::<Gf2>(&[1, 1, 0, 1]),
        poly_u64::<Gf2>(&[1]),
    ]);
    let p_ext = SimpleExtension::new(pointless, limits).expect("pointless curve over GF(2)");
    assert!(p_ext.genus() >= 1);
    let p_ff = FunctionField::from(p_ext);
    let rats = p_ff.rational_places(limits).expect("rational places");
    assert!(rats.is_empty(), "curve has zero GF(2)-rational places");
    let deg2 = p_ff.places_of_degree(2, limits).expect("deg 2 places");
    assert!(!deg2.is_empty(), "has degree-2 closed places");
}

#[test]
fn divisor_arithmetic_and_non_panicking_predicates() {
    let f1 = FunctionField::from(RationalField::<Gf4>::new().expect("f1"));
    let f2 = FunctionField::from(RationalField::<Gf4>::new().expect("f2"));
    assert!(!f1.same_field(&f2));
    assert_ne!(f1, f2);

    let p0 = f1.places_above_x(Elem::<Gf4>::ZERO).expect("p0")[0].clone();
    let p1 = f1.places_above_x(Elem::<Gf4>::ONE).expect("p1")[0].clone();
    let q0 = f2.places_above_x(Elem::<Gf4>::ZERO).expect("q0")[0].clone();
    assert!(f1.owns_place(&p0));
    assert!(!f1.owns_place(&q0));
    assert_ne!(p0, q0);

    let d1 = Divisor::from_terms(&f1, [(p0.clone(), 3), (p1.clone(), -2)]).expect("d1");
    let d2 = Divisor::from_terms(&f1, [(p0.clone(), -1), (p1.clone(), 5)]).expect("d2");
    assert_eq!(d1.degree().expect("deg"), 1);
    assert!(!d1.is_effective());
    assert!(d1.positive_part().is_effective());
    assert_eq!(d1.positive_part().coefficient(&p0), 3);
    assert_eq!(d1.negative_part().expect("neg").coefficient(&p1), 2);
    assert_eq!(d1.min(&d2).coefficient(&p0), -1);
    assert_eq!(d1.max(&d2).coefficient(&p1), 5);
    assert_eq!(d1.add(&d2).expect("add").coefficient(&p0), 2);
    assert_eq!(d1.sub(&d1).expect("sub"), f1.zero_divisor());
}

#[test]
fn newton_expand_window_handles_negative_and_zero_cutoffs_with_poles() {
    use funcfield::curves::hermitian;
    use funcfield::place::{ExpansionWorkspace, LaurentJet};

    type Fp7 = FiniteField<7, 1, Residue>;

    let limits = Limits::default();

    // 1. RationalField: pure power denominator f = 1 / (x - alpha)^6 + 4 / (x - alpha)^2
    //    + 1 / ((x - alpha)^5 * (x - beta)) over GF(7), expanded at P = (alpha) with
    //    purely negative cutoffs and cutoff == 0.
    let rf7 = RationalField::<Fp7>::new().expect("P^1 F7");
    let f7 = FunctionField::from(rf7.clone());
    let alpha = Elem::<Fp7>::from_residue(3).expect("3");
    let beta = Elem::<Fp7>::from_residue(5).expect("5");
    let p_alpha = rf7.finite_place(alpha).expect("rational place");
    let param = f7.canonical_parameter(&p_alpha).expect("param");
    let x = f7.x().expect("x");
    let x_minus_a = x.sub(&f7.constant(alpha).expect("a")).expect("x-a");
    let x_minus_b = x.sub(&f7.constant(beta).expect("b")).expect("x-b");
    let pow2 = x_minus_a.mul(&x_minus_a).expect("p2");
    let pow4 = pow2.mul(&pow2).expect("p4");
    let pow5 = pow4.mul(&x_minus_a).expect("p5");
    let pow6 = pow4.mul(&pow2).expect("p6");
    let one = f7.one().expect("1");
    let c2 = f7
        .constant(Elem::<Fp7>::from_residue(4).expect("4"))
        .expect("4");
    let den_mix = pow5.mul(&x_minus_b).expect("mix");
    let f_rat = one
        .div(&pow6)
        .expect("1/p6")
        .add(&c2.div(&pow2).expect("4/p2"))
        .expect("+")
        .add(&one.div(&den_mix).expect("1/mix"))
        .expect("+");

    // Ground truth from a wide positive-cutoff expansion [-8, 4).
    let mut ref_ws = ExpansionWorkspace::<Fp7>::new();
    let mut ref_buf = vec![Elem::<Fp7>::ZERO; 12];
    f_rat
        .expand_window_into(&param, -8, 4, &mut ref_ws, &mut ref_buf)
        .expect("reference [-8, 4)");
    // Leading pole at t^{-6} must be 1.
    assert_eq!(ref_buf[0], Elem::<Fp7>::ZERO);
    assert_eq!(ref_buf[1], Elem::<Fp7>::ZERO);
    assert_eq!(ref_buf[2], Elem::<Fp7>::ONE);

    // Purely negative cutoff [-8, -2) (starts below pole, ends strictly negative).
    let mut ws = ExpansionWorkspace::<Fp7>::new();
    let mut win_neg = vec![Elem::<Fp7>::ZERO; 6];
    f_rat
        .expand_window_into(&param, -8, -2, &mut ws, &mut win_neg)
        .expect("[-8, -2)");
    assert_eq!(win_neg, ref_buf[0..6]);

    // Exact pole-start negative window [-6, -1).
    let mut win_exact = vec![Elem::<Fp7>::ZERO; 5];
    f_rat
        .expand_window_into(&param, -6, -1, &mut ws, &mut win_exact)
        .expect("[-6, -1)");
    assert_eq!(win_exact, ref_buf[2..7]);

    // Cutoff == 0 window [-8, 0) (all polar terms).
    let mut win_zero = vec![Elem::<Fp7>::ZERO; 8];
    f_rat
        .expand_window_into(&param, -8, 0, &mut ws, &mut win_zero)
        .expect("[-8, 0)");
    assert_eq!(win_zero, ref_buf[0..8]);

    // Window strictly below the pole order [-12, -7): legitimately all zeros.
    let mut win_below = vec![Elem::<Fp7>::ONE; 5];
    f_rat
        .expand_window_into(&param, -12, -7, &mut ws, &mut win_below)
        .expect("[-12, -7)");
    assert!(win_below.iter().all(|c| c.is_zero()));

    // Window starting ABOVE pole order [-4, -1): must reject with InvalidCurveParameters!
    let mut win_too_high = vec![Elem::<Fp7>::ZERO; 3];
    let err = f_rat
        .expand_window_into(&param, -4, -1, &mut ws, &mut win_too_high)
        .unwrap_err();
    assert!(matches!(err, Error::InvalidCurveParameters { .. }));

    // Also verify `expand_into` directly with negative cutoff = -2 and cutoff = 0.
    let mut jet_neg = LaurentJet::zero(param.clone(), -6, -2);
    f_rat
        .expand_into(&param, -2, &mut ws, &mut jet_neg)
        .expect("expand_into cutoff -2");
    for (idx, exp) in (-6..-2).enumerate() {
        assert_eq!(jet_neg.coefficient(exp), Some(ref_buf[2 + idx]));
    }

    // 2. SimpleExtension (Hermitian curve over GF(4)): unramified finite rational place
    //    with a pure power denominator 1/(x - x(P))^5 * (y + 1) expanded over [-7, -1) and [-7, 0).
    let herm = hermitian::<Gf4>(limits).expect("Hermitian GF(4)");
    let hf = herm.field();
    let p_inf = herm.distinguished_pole().expect("P_inf").clone();
    let p_fin = hf
        .rational_places(limits)
        .expect("places")
        .into_iter()
        .find(|p| p != &p_inf)
        .expect("finite rational place");
    let h_param = hf.canonical_parameter(&p_fin).expect("h_param");
    let ax = p_fin.x_coordinate().expect("x coord");
    let hx = hf.x().expect("hx");
    let hy = hf.as_simple().expect("simple").y().expect("hy");
    let h_dx = hx.sub(&hf.constant(ax).expect("ax")).expect("x-ax");
    let h_dx2 = h_dx.mul(&h_dx).expect("dx2");
    let h_dx5 = h_dx2.mul(&h_dx2).expect("dx4").mul(&h_dx).expect("dx5");
    let f_herm = hy
        .add(&hf.one().expect("1"))
        .expect("y+1")
        .div(&h_dx5)
        .expect("(y+1)/(x-ax)^5");

    let mut h_ref_ws = ExpansionWorkspace::<Gf4>::new();
    let mut h_ref = vec![Elem::<Gf4>::ZERO; 10];
    f_herm
        .expand_window_into(&h_param, -7, 3, &mut h_ref_ws, &mut h_ref)
        .expect("herm ref [-7, 3)");
    assert!(
        h_ref[..6].iter().any(|c| !c.is_zero()),
        "polar part must be nonzero"
    );

    let mut h_ws = ExpansionWorkspace::<Gf4>::new();
    let mut h_neg = vec![Elem::<Gf4>::ZERO; 6];
    f_herm
        .expand_window_into(&h_param, -7, -1, &mut h_ws, &mut h_neg)
        .expect("herm [-7, -1)");
    assert_eq!(h_neg, h_ref[0..6]);

    let mut h_zero = vec![Elem::<Gf4>::ZERO; 7];
    f_herm
        .expand_window_into(&h_param, -7, 0, &mut h_ws, &mut h_zero)
        .expect("herm [-7, 0)");
    assert_eq!(h_zero, h_ref[0..7]);
}
