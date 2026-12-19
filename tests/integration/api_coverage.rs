//! Comprehensive API, algebraic edge-case, error-path, and cross-presentation
//! coverage suite for `funcfield`.

use fgf::prime::Residue as PrimeResidue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, binary};
use funcfield::curves::{
    AdditiveFibres, Family, artin_schreier, c_ab, elliptic, garcia_stichtenoth_tame,
    garcia_stichtenoth_wild, hermitian, hyperelliptic, klein_quartic, kummer, norm_trace,
    projective_line, suzuki,
};
use funcfield::differential::{Differential, SimplePoleDifferential};
use funcfield::divisor::Divisor;
use funcfield::error::Error;
use funcfield::field::{FunctionField, RationalField, RecursiveTower, TowerStep};
use funcfield::function::{RationalFunction, SimpleElement, TowerElement};
use funcfield::params::Limits;
use funcfield::place::{ExpansionWorkspace, LaurentJet, PlaceValue, Valuation};
use funcfield::space::EvaluationWorkspace;
use poly_ring::poly::{BivariatePolynomial, Polynomial};

type Gf2 = FiniteField<2, 1, PrimeResidue>;
type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
type Gf8 = FiniteField<2, 3, binary::Polynomial<0b1011>>;
type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;
type Fp5 = FiniteField<5, 1, PrimeResidue>;
type Fp7 = FiniteField<7, 1, PrimeResidue>;

fn poly_u64<F: FieldBuffer>(coeffs: &[u64]) -> Polynomial<F> {
    let elems: Vec<_> = coeffs
        .iter()
        .map(|&v| Elem::<F>::from_residue(v).expect("residue"))
        .collect();
    Polynomial::from_coefficients(&elems).expect("poly")
}

fn poly_idx<F: FieldBuffer>(indices: &[u128]) -> Polynomial<F> {
    let elems: Vec<_> = indices
        .iter()
        .map(|&i| Elem::<F>::from_index(i).expect("idx"))
        .collect();
    Polynomial::from_coefficients(&elems).expect("poly")
}

#[test]
fn error_display_and_from_conversions() {
    let variants = [
        Error::GeometryOverflow { resource: "res" },
        Error::ReserveFailed { bytes: 64 },
        Error::ResourceLimit {
            resource: "genus",
            required: 10,
            limit: 5,
        },
        Error::InvalidPolynomial { reason: "bad" },
        Error::Inseparable,
        Error::Reducible,
        Error::ConstantFieldExtension { degree: 2 },
        Error::SingularModel { reason: "node" },
        Error::InvalidTower {
            level: 2,
            reason: "wild",
        },
        Error::UnsupportedField {
            family: "suzuki",
            reason: "char",
        },
        Error::InvalidCurveParameters { reason: "param" },
        Error::DivisionByZero,
        Error::ZeroPrincipalDivisor,
    ];
    for err in &variants {
        let s = format!("{err}");
        assert!(!s.is_empty());
        let dbg = format!("{err:?}");
        assert!(!dbg.is_empty());
    }

    // From<AllocationError>
    let alloc_err = poly_ring::AllocationError {
        context: "test",
        elements: 16,
        element_size: 4,
    };
    assert_eq!(Error::from(alloc_err), Error::ReserveFailed { bytes: 64 });

    // From<CapacityError>
    let cap_err = gfm::dense::Matrix::<Gf4>::zeros(usize::MAX, 2).unwrap_err();
    assert!(matches!(
        Error::from(cap_err),
        Error::GeometryOverflow { .. }
    ));

    // From<MatrixError>
    let mat_ovf = polymat::MatrixError::GeometryOverflow { context: "ctx" };
    assert_eq!(
        Error::from(mat_ovf),
        Error::GeometryOverflow { resource: "ctx" }
    );
    let mat_alloc = polymat::MatrixError::AllocationFailed { entries: 4 };
    assert!(matches!(
        Error::from(mat_alloc),
        Error::ReserveFailed { .. }
    ));
    let mat_poly = polymat::MatrixError::Polynomial(poly_ring::AllocationError {
        context: "test",
        elements: 2,
        element_size: 8,
    });
    assert_eq!(Error::from(mat_poly), Error::ReserveFailed { bytes: 16 });
    let mat_other = polymat::MatrixError::DimensionMismatch {
        context: "ctx",
        expected: 2,
        found: 3,
    };
    assert!(matches!(
        Error::from(mat_other),
        Error::GeometryOverflow { .. }
    ));

    // From<OrderDomainError>
    let od_ovf = order_domain::error::Error::GeometryOverflow { resource: "od" };
    assert_eq!(
        Error::from(od_ovf),
        Error::GeometryOverflow { resource: "od" }
    );
    let od_res = order_domain::error::Error::ReserveFailed { bytes: 12 };
    assert_eq!(Error::from(od_res), Error::ReserveFailed { bytes: 12 });
    let od_lim = order_domain::error::Error::ResourceLimit {
        resource: "r",
        required: 9,
        limit: 4,
    };
    assert_eq!(
        Error::from(od_lim),
        Error::ResourceLimit {
            resource: "r",
            required: 9,
            limit: 4,
        }
    );
    let od_other = order_domain::error::Error::NotZeroDimensional;
    assert!(matches!(
        Error::from(od_other),
        Error::InvalidCurveParameters { .. }
    ));
}

#[test]
fn limits_builders_getters_and_triggers() {
    let lim = Limits::default()
        .with_max_extension_degree(12)
        .with_max_relative_degree(6)
        .with_max_coefficient_degree(32)
        .with_max_tower_height(5)
        .with_max_genus(20)
        .with_max_place_degree(8)
        .with_max_places(100)
        .with_max_divisor_degree(40)
        .with_max_precision(64)
        .with_max_candidate_dimension(50)
        .with_max_workspace_bytes(1024 * 1024);

    assert_eq!(lim.max_extension_degree(), 12);
    assert_eq!(lim.max_relative_degree(), 6);
    assert_eq!(lim.max_coefficient_degree(), 32);
    assert_eq!(lim.max_tower_height(), 5);
    assert_eq!(lim.max_genus(), 20);
    assert_eq!(lim.max_place_degree(), 8);
    assert_eq!(lim.max_places(), 100);
    assert_eq!(lim.max_divisor_degree(), 40);
    assert_eq!(lim.max_precision(), 64);
    assert_eq!(lim.max_candidate_dimension(), 50);
    assert_eq!(lim.max_workspace_bytes(), 1024 * 1024);
    assert!(!format!("{lim:?}").is_empty());

    // Trigger various ResourceLimit paths cleanly!
    let c = hermitian::<Gf4>(Limits::default()).expect("Hermitian GF4");
    let ff = c.field();
    let p_inf = c.distinguished_pole().expect("P_inf").clone();

    // max_places: both preflight (q > max_places) and loop count (q <= max_places < #places)!
    assert!(matches!(
        ff.rational_places(Limits::default().with_max_places(2)),
        Err(Error::ResourceLimit {
            resource: "place enumeration base field order",
            ..
        })
    ));
    assert!(matches!(
        ff.rational_places(Limits::default().with_max_places(5)),
        Err(Error::ResourceLimit {
            resource: "place count",
            ..
        })
    ));
    // max_place_degree
    assert!(matches!(
        ff.places_of_degree(2, Limits::default().with_max_place_degree(1)),
        Err(Error::ResourceLimit {
            resource: "place degree",
            ..
        })
    ));
    // max_divisor_degree
    let big_div = Divisor::from_place(p_inf.as_place().clone(), 20);
    assert!(matches!(
        ff.riemann_roch_space(&big_div, Limits::default().with_max_divisor_degree(5)),
        Err(Error::ResourceLimit {
            resource: "divisor degree",
            ..
        })
    ));
    // max_genus
    assert!(matches!(
        hermitian::<Gf16>(Limits::default().with_max_genus(2)),
        Err(Error::ResourceLimit {
            resource: "genus",
            ..
        })
    ));
    // max_tower_height
    assert!(matches!(
        garcia_stichtenoth_wild::<Gf4>(3, Limits::default().with_max_tower_height(2)),
        Err(Error::ResourceLimit {
            resource: "tower height",
            ..
        })
    ));
    // max_relative_degree
    assert!(matches!(
        garcia_stichtenoth_wild::<Gf16>(1, Limits::default().with_max_relative_degree(2)),
        Err(Error::ResourceLimit {
            resource: "relative degree",
            ..
        })
    ));
    // max_coefficient_degree
    assert!(matches!(
        hermitian::<Gf16>(Limits::default().with_max_coefficient_degree(2)),
        Err(Error::ResourceLimit {
            resource: "coefficient degree",
            ..
        })
    ));
    // max_precision
    let sp = ff
        .riemann_roch_space(
            &Divisor::from_place(p_inf.as_place().clone(), 4),
            Limits::default(),
        )
        .expect("sp");
    let param = ff.canonical_parameter(&p_inf).expect("param");
    assert!(matches!(
        sp.local_jet_map(param, Limits::default().with_max_precision(1)),
        Err(Error::ResourceLimit {
            resource: "expansion precision",
            ..
        })
    ));
    // max_workspace_bytes
    let aff: Vec<_> = ff
        .rational_places(Limits::default())
        .expect("places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    assert!(matches!(
        sp.evaluation_plan(aff, Limits::default().with_max_workspace_bytes(4)),
        Err(Error::ResourceLimit {
            resource: "workspace bytes",
            ..
        })
    ));
}

#[test]
fn residue_field_and_residue_full_arithmetic() {
    let rf = RationalField::<Gf2>::new().expect("P^1 GF2");
    let p_deg2 = rf.place_over(&poly_u64::<Gf2>(&[1, 1, 1])).expect("deg 2");
    let p_deg3 = rf
        .place_over(&poly_u64::<Gf2>(&[1, 1, 0, 1]))
        .expect("deg 3");
    let k2 = p_deg2.residue_field();
    let k3 = p_deg3.residue_field();
    assert_eq!(k2.degree(), 2);
    assert_eq!(k3.degree(), 3);
    assert_ne!(k2, k3);
    assert!(!format!("{k2:?}").is_empty());

    let zero = k2.zero();
    let one = k2.one().expect("1");
    let t = k2.from_polynomial(&poly_u64::<Gf2>(&[0, 1])).expect("T");
    let t1 = t.add(&one).expect("T + 1");
    assert_eq!(t.residue_field(), k2);
    assert!(zero.is_zero());
    assert_eq!(zero.as_base(), Some(Elem::<Gf2>::ZERO));
    assert_eq!(one.as_base(), Some(Elem::<Gf2>::ONE));
    assert_eq!(t.as_base(), None);
    assert_eq!(t.neg(), t);
    assert_eq!(t1.sub(&one).expect("sub"), t);
    // In GF(4) = GF(2)[T]/(T^2 + T + 1): T * (T + 1) = 1!
    assert_eq!(t.mul(&t1).expect("mul"), one);
    assert_eq!(t.inv().expect("inv"), t1);
    assert_eq!(one.div(&t).expect("div"), t1);
    assert_eq!(t.trace(), Elem::<Gf2>::ONE);
    assert_eq!(one.trace(), Elem::<Gf2>::ZERO);
    assert_eq!(zero.inv(), Err(Error::DivisionByZero));
    assert_eq!(t.div(&zero), Err(Error::DivisionByZero));
}

#[test]
#[should_panic(expected = "different residue fields")]
fn residue_cross_place_add_panics() {
    let rf = RationalField::<Gf2>::new().expect("P^1 GF2");
    let p0 = rf.finite_place(Elem::<Gf2>::ZERO).expect("0");
    let p1 = rf.finite_place(Elem::<Gf2>::ONE).expect("1");
    let a = p0.as_place().residue_field().one().expect("1");
    let b = p1.as_place().residue_field().one().expect("1");
    let _ = a.add(&b);
}

#[test]
fn laurent_jet_local_parameter_and_newton_poles() {
    let limits = Limits::default();
    // 1. RationalField: LaurentJet full ops + custom uniformizer + Newton pole inversion!
    let rf = RationalField::<Fp5>::new().expect("P^1 F5");
    let ff_r = FunctionField::from(rf.clone());
    let p0 = rf.finite_place(Elem::<Fp5>::ZERO).expect("x = 0");
    let p1 = rf.finite_place(Elem::<Fp5>::ONE).expect("x = 1");
    let param0 = ff_r.canonical_parameter(&p0).expect("param0");
    let param0_b = ff_r.canonical_parameter(&p0).expect("param0_b");
    let param1 = ff_r.canonical_parameter(&p1).expect("param1");
    assert_eq!(param0, param0_b);
    assert_ne!(param0, param1);
    assert!(param0.is_canonical());
    assert!(!format!("{param0:?}").is_empty());

    // Custom uniformizer u = x / (1 + x) has v_0(u) == 1!
    let x = ff_r.x().expect("x");
    let one = ff_r.one().expect("1");
    let x_plus_1 = x.add(&one).expect("x+1");
    let custom_u = x.div(&x_plus_1).expect("x/(1+x)");
    let cparam = ff_r
        .custom_parameter(&p0, &custom_u)
        .expect("custom uniformizer");
    assert!(!cparam.is_canonical());
    assert_ne!(cparam, param0);
    assert_eq!(cparam, cparam.clone());
    // Non-uniformizer (x^2 has v_0 = 2 != 1) rejected cleanly!
    let x2 = x.mul(&x).expect("x^2");
    assert!(matches!(
        ff_r.custom_parameter(&p0, &x2),
        Err(Error::InvalidCurveParameters { .. })
    ));

    // Expand f = (1 + 2x) / (x * (1 + x)) at x = 0 (pole of order 1, triggers Newton denom inversion!)
    let two = Elem::<Fp5>::from_residue(2).expect("2");
    let num_f = one.add(&x.scale(two)).expect("1 + 2x");
    let den_f = x.mul(&x_plus_1).expect("x(1+x)");
    let f_pole = num_f.div(&den_f).expect("f_pole");

    let mut ws = ExpansionWorkspace::<Fp5>::default();
    let mut jet_a = LaurentJet::zero(param0.clone(), 0, 0);
    f_pole
        .expand_into(&param0, 5, &mut ws, &mut jet_a)
        .expect("expand pole via Newton");
    assert!(ws.retained_bytes() > 0);
    assert!(!format!("{ws:?}").is_empty());
    assert_eq!(jet_a.place(), &p0);
    assert_eq!(jet_a.parameter(), &param0);
    assert_eq!(jet_a.start(), -1);
    assert_eq!(jet_a.cutoff(), 5);
    assert_eq!(jet_a.precision(), 6);
    assert_eq!(jet_a.valuation(), Some(-1));
    assert_eq!(jet_a.residue(), Some(Elem::<Fp5>::ONE));
    assert_eq!(jet_a.coefficient(5), None);
    assert_eq!(jet_a.coefficient(-3), Some(Elem::<Fp5>::ZERO));
    assert!(!jet_a.is_zero_to_cutoff());
    assert!(!jet_a.as_polynomial().is_zero());

    // Jet arithmetic: add, sub, neg, scale, mul, truncate, formal_derivative!
    let jet_x = x.expand(&param0, 5).expect("jet x");
    let jet_prod = jet_a.mul(&jet_x).expect("f * x");
    // f * x = (1 + 2x) / (1 + x) = 1 + x - x^2 + x^3 - ...
    assert_eq!(jet_prod.valuation(), Some(0));
    assert_eq!(jet_prod.coefficient(0), Some(Elem::<Fp5>::ONE));
    assert_eq!(jet_prod.coefficient(1), Some(Elem::<Fp5>::ONE));
    let jet_sum = jet_a.add(&jet_x).expect("add");
    assert_eq!(jet_sum.sub(&jet_x).expect("sub"), jet_a);
    assert_eq!(jet_a.add(&jet_a.neg()).expect("a + (-a)").valuation(), None);
    assert_eq!(jet_x.scale(two).coefficient(1), Some(two));
    let jet_trunc = jet_a.truncate(2);
    assert_eq!(jet_trunc.cutoff(), 2);
    let jet_deriv = jet_a.formal_derivative().expect("d/dt");
    assert_eq!(jet_deriv.valuation(), Some(-2));
    assert_eq!(jet_deriv.coefficient(-2), Some(Elem::<Fp5>::ONE.neg()));

    // expand_window_into with pole exceeding window start -> InvalidCurveParameters!
    let mut win_buf = vec![Elem::<Fp5>::ZERO; 4];
    assert!(matches!(
        f_pole.expand_window_into(&param0, 0, 4, &mut ws, &mut win_buf),
        Err(Error::InvalidCurveParameters { .. })
    ));
    // With window [-1, 4): succeeds!
    let mut win_ok = vec![Elem::<Fp5>::ZERO; 5];
    f_pole
        .expand_window_into(&param0, -1, 4, &mut ws, &mut win_ok)
        .expect("window ok");
    assert_eq!(win_ok[0], Elem::<Fp5>::ONE);

    // Custom parameter expansion: since u = x / (1 + x) => x = u / (1 - u),
    // f_pole = (1 + 2x)/(x(1+x)) = (1 - u^2)/u = 1/u + 0 - u (exact!)
    let jet_custom = f_pole.expand(&cparam, 3).expect("custom jet");
    assert_eq!(jet_custom.coefficient(-1), Some(Elem::<Fp5>::ONE));
    assert_eq!(jet_custom.coefficient(0), Some(Elem::<Fp5>::ZERO));
    assert_eq!(jet_custom.coefficient(1), Some(Elem::<Fp5>::ONE.neg()));

    // Also test SimpleExtension pole in Newton fast path AND higher-degree place expansion!
    let herm = hermitian::<Gf4>(limits).expect("Hermitian GF4");
    let hff = herm.field();
    let h_x = hff.x().expect("x");
    let h_y = hff.as_simple().expect("simple").y().expect("y");
    let h_p0 = hff.places_above_x(Elem::<Gf4>::ZERO).expect("x=0")[0]
        .as_rational()
        .expect("deg 1");
    let h_param = hff.canonical_parameter(&h_p0).expect("h_param");
    let h_func = h_y
        .add(&hff.one().expect("1"))
        .expect("y+1")
        .div(&h_x)
        .expect("(y+1)/x");
    let mut h_ws = ExpansionWorkspace::<Gf4>::new();
    let mut h_jet = LaurentJet::zero(h_param.clone(), 0, 0);
    h_func
        .expand_into(&h_param, 4, &mut h_ws, &mut h_jet)
        .expect("simple Newton pole");
    assert_eq!(h_jet.valuation(), Some(-1));

    // Maximal Hermitian over GF(4) has N_1 = N_2 = 9, so zero degree-2 places!
    assert!(hff.places_of_degree(2, limits).expect("deg-2").is_empty());

    // Higher-degree place on a SimpleExtension (y^2 + y = x^3 over GF(2) has a
    // degree-2 place above x^2 + x + 1, triggering Teichmüller / pow_omega_mod!).
    let e_gf2 = elliptic::<Gf2>(
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ONE,
        Elem::<Gf2>::ZERO,
        Elem::<Gf2>::ZERO,
        limits,
    )
    .expect("E/GF2");
    let e_ff = e_gf2.field();
    let deg2_places = e_ff
        .places_of_degree(2, limits)
        .expect("E/GF2 deg-2 places");
    assert!(!deg2_places.is_empty());
    let p_deg2 = &deg2_places[0];
    let bp = p_deg2.base_prime().expect("finite");
    let inv_bp = e_ff
        .from_rational_function(
            RationalFunction::new(Polynomial::one().unwrap(), bp.clone()).unwrap(),
        )
        .expect("1/p");
    let om_deg2 = e_ff.differential(inv_bp);
    let res_deg2 = om_deg2.residue(p_deg2).expect("deg-2 simple residue");
    assert!(!res_deg2.is_zero());
}

#[test]
#[should_panic(expected = "different local parameters")]
fn laurent_jet_cross_param_add_panics() {
    let rf = RationalField::<Fp5>::new().expect("P^1");
    let ff = FunctionField::from(rf.clone());
    let p0 = rf.finite_place(Elem::<Fp5>::ZERO).expect("0");
    let p1 = rf.finite_place(Elem::<Fp5>::ONE).expect("1");
    let j0 = LaurentJet::zero(ff.canonical_parameter(&p0).expect("p0"), 0, 3);
    let j1 = LaurentJet::zero(ff.canonical_parameter(&p1).expect("p1"), 0, 3);
    let _ = j0.add(&j1);
}

#[test]
fn coordinates_eval_plan_jet_map_and_rr_space_edges() {
    let limits = Limits::default();
    let c = hermitian::<Gf4>(limits).expect("Hermitian GF4");
    let ff = c.field();
    let p_inf = c.distinguished_pole().expect("P_inf").clone();
    let aff: Vec<_> = ff
        .rational_places(limits)
        .expect("rat")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();

    // Negative-degree divisor => zero-dimensional RiemannRochSpace!
    let neg_div = Divisor::from_place(p_inf.as_place().clone(), -2);
    let zero_sp = ff
        .riemann_roch_space(&neg_div, limits)
        .expect("L(-2 P_inf)");
    assert!(zero_sp.is_zero_space());
    assert_eq!(zero_sp.dimension(), 0);
    assert_eq!(*zero_sp.field(), *ff);
    assert_eq!(zero_sp.anchor_place(), p_inf.as_place());
    assert_eq!(zero_sp.divisor(), &neg_div);
    assert_eq!(zero_sp, zero_sp.clone());
    assert!(!format!("{zero_sp:?}").is_empty());
    let empty_coords = zero_sp.coordinates(&[]);
    assert!(empty_coords.is_empty());
    assert!(empty_coords.is_zero());
    assert_eq!(empty_coords.len(), 0);
    assert_eq!(
        zero_sp
            .coordinates_of(&ff.zero().expect("0"))
            .expect("coords 0"),
        Some(empty_coords)
    );
    assert_eq!(
        zero_sp
            .coordinates_of(&ff.one().expect("1"))
            .expect("coords 1"),
        None
    );

    // Positive space L(4 P_inf): Coordinates ops, EvaluationPlan exports, OnePointBasis accessors!
    let div4 = Divisor::from_place(p_inf.as_place().clone(), 4);
    let sp4 = ff.riemann_roch_space(&div4, limits).expect("L(4 P_inf)");
    assert_ne!(sp4, zero_sp);
    let c1 = sp4.coordinates(&[
        Elem::<Gf4>::ONE,
        Elem::<Gf4>::ZERO,
        Elem::<Gf4>::ONE,
        Elem::<Gf4>::ZERO,
    ]);
    let c2 = sp4.coordinates(&[
        Elem::<Gf4>::ZERO,
        Elem::<Gf4>::ONE,
        Elem::<Gf4>::ONE,
        Elem::<Gf4>::ZERO,
    ]);
    assert!(c1.same_space(&c2));
    assert!(!c1.is_zero());
    assert_eq!(c1.len(), 4);
    assert!(!format!("{c1:?}").is_empty());
    let c_sum = c1.add(&c2);
    assert_eq!(c_sum.sub(&c2), c1);
    let alpha = Elem::<Gf4>::from_index(2).expect("alpha");
    assert_eq!(c1.scale(alpha).as_slice()[0], alpha);
    // Function outside L(4 P_inf) returns Ok(None) from coordinates_of!
    let x = ff.x().expect("x");
    let x3 = x.pow(3).expect("x^3"); // pole order 6 > 4
    assert_eq!(sp4.coordinates_of(&x3).expect("outside"), None);

    // EvaluationPlan full surface
    let plan = sp4.evaluation_plan(aff.clone(), limits).expect("plan");
    assert!(plan.belongs_to(&sp4));
    assert!(!plan.belongs_to(&zero_sp));
    assert_eq!(plan.dimension(), 4);
    assert_eq!(plan.point_count(), aff.len());
    assert_eq!(plan.places().len(), aff.len());
    assert!(!format!("{plan:?}").is_empty());
    let mut ews = EvaluationWorkspace::<Gf4>::default();
    let mut out = vec![Elem::<Gf4>::ZERO; aff.len()];
    plan.evaluate_slice_into(c1.as_slice(), &mut ews, &mut out)
        .expect("eval_slice");
    assert!(ews.retained_bytes() >= aff.len());
    assert!(!format!("{ews:?}").is_empty());
    let mat = plan.to_matrix().expect("to_matrix");
    assert_eq!(mat.rows(), 4);
    assert_eq!(mat.cols(), aff.len());
    let ev_tbl = plan.to_evaluation_table(limits).expect("to_eval_table");
    assert_eq!(ev_tbl.basis_count(), 4);
    assert_eq!(ev_tbl.point_count(), aff.len());

    // Pole in evaluation places is rejected cleanly!
    assert!(matches!(
        sp4.evaluation_plan(vec![p_inf.clone()], limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    // Empty evaluation plan -> to_evaluation_table rejected cleanly!
    let empty_plan = sp4.evaluation_plan(Vec::new(), limits).expect("empty plan");
    assert!(matches!(
        empty_plan.to_evaluation_table(limits),
        Err(Error::InvalidCurveParameters { .. })
    ));

    // OnePointBasis accessors & error branches
    let opb = ff.one_point_basis(p_inf.clone(), 6, limits).expect("opb");
    assert_eq!(*opb.field(), *ff);
    assert_eq!(opb.pole(), &p_inf);
    assert_eq!(opb.max_pole_order(), 6);
    assert_eq!(opb.semigroup().genus(), 1);
    assert_eq!(opb.apery_relations().multiplicity(), 2);
    assert_eq!(opb.semigroup_algebra().semigroup(), opb.semigroup());
    assert!(!format!("{opb:?}").is_empty());
    let opb_tbl = opb.to_evaluation_table(&aff, limits).expect("opb eval");
    assert_eq!(opb_tbl.point_count(), aff.len());
    let _van = opb.vanishing_ideal_basis(&aff).expect("vanishing ideal");

    // LocalJetMap accessors, zero-space, and below-cutoff error
    let param_aff0 = ff.canonical_parameter(&aff[0]).expect("param aff0");
    let jmap = sp4.local_jet_map(param_aff0.clone(), limits).expect("jmap");
    assert!(!format!("{jmap:?}").is_empty());
    assert_eq!(jmap.parameter(), &param_aff0);
    assert_eq!(jmap.start(), 0);
    assert!(jmap.injective_precision() >= 4);
    let short_jet = LaurentJet::zero(param_aff0.clone(), 0, jmap.injective_cutoff() - 1);
    assert!(matches!(
        jmap.from_jet(&short_jet),
        Err(Error::InvalidCurveParameters { .. })
    ));
    let zmap = zero_sp
        .local_jet_map(param_aff0.clone(), limits)
        .expect("zero jmap");
    assert_eq!(
        zmap.from_jet(&LaurentJet::zero(param_aff0.clone(), 0, 2))
            .expect("zero from_jet"),
        Some(zero_sp.coordinates(&[]))
    );
    let nz_jet = ff.one().unwrap().expand(&param_aff0, 2).expect("1 jet");
    assert_eq!(zmap.from_jet(&nz_jet).expect("nz zero space"), None);
}

#[test]
fn rational_simple_tower_elements_and_function_ops() {
    let limits = Limits::default();

    // 1. RationalFunction full API
    assert_eq!(
        RationalFunction::<Fp5>::new(Polynomial::one().unwrap(), Polynomial::zero()),
        Err(Error::DivisionByZero)
    );
    let r0 = RationalFunction::<Fp5>::zero().expect("0");
    let r1 = RationalFunction::<Fp5>::one().expect("1");
    let rx = RationalFunction::<Fp5>::variable().expect("x");
    let rc = RationalFunction::<Fp5>::constant(Elem::<Fp5>::from_residue(3).unwrap()).expect("3");
    assert!(r1.is_one());
    assert!(!rx.is_one());
    assert_eq!(r0.as_constant(), Some(Elem::<Fp5>::ZERO));
    assert_eq!(
        rc.as_constant(),
        Some(Elem::<Fp5>::from_residue(3).unwrap())
    );
    assert_eq!(rx.as_constant(), None);
    assert_eq!(rx.pow(0).expect("x^0"), r1);
    assert_eq!(
        rx.pow(3).expect("x^3"),
        rx.mul(&rx).unwrap().mul(&rx).unwrap()
    );
    assert_eq!(rx.pow(-2).expect("x^-2"), rx.inv().unwrap().pow(2).unwrap());
    assert_eq!(r0.pow(-1), Err(Error::DivisionByZero));
    assert_eq!(r0.inv(), Err(Error::DivisionByZero));
    assert_eq!(rx.div(&r0), Err(Error::DivisionByZero));
    assert_eq!(rx.div(&rx).expect("x/x"), r1);
    assert_eq!(rx.sub(&rx).expect("x-x"), r0);
    // d/dx (x / (x + 1)) = 1 / (x + 1)^2
    let xp1 = rx.add(&r1).expect("x+1");
    let frac = rx.div(&xp1).expect("x/(x+1)");
    let dfrac = frac.formal_derivative().expect("d/dx");
    assert_eq!(dfrac, r1.div(&xp1.pow(2).unwrap()).unwrap());

    // 2. SimpleElement & SimpleExtension full API
    let herm = hermitian::<Gf4>(limits).expect("Hermitian GF4");
    let s_ext = herm.field().as_simple().expect("simple");
    assert_eq!(s_ext, s_ext.clone());
    assert!(!format!("{s_ext:?}").is_empty());
    assert_eq!(s_ext.equation().y_degree(), Some(2));
    let se_one = SimpleElement::from_coefficients(vec![
        RationalFunction::<Gf4>::one().unwrap(),
        RationalFunction::<Gf4>::zero().unwrap(),
    ])
    .expect("se one");
    assert!(se_one.is_one());
    assert_eq!(se_one.as_constant(), Some(Elem::<Gf4>::ONE));
    assert_eq!(
        se_one.as_rational(),
        Some(&RationalFunction::<Gf4>::one().unwrap())
    );
    assert_eq!(
        se_one.coefficient(1),
        &RationalFunction::<Gf4>::zero().unwrap()
    );
    assert!(
        s_ext
            .from_element(se_one.clone())
            .expect("from_elem")
            .is_one()
    );
    // Wrong degree SimpleElement rejected!
    let bad_se = SimpleElement::from_coefficients(vec![RationalFunction::<Gf4>::one().unwrap()])
        .expect("deg 1");
    assert!(matches!(
        s_ext.from_element(bad_se),
        Err(Error::InvalidPolynomial { .. })
    ));
    let y_fn = s_ext.y().expect("y");
    let se_y = y_fn.as_simple().expect("as_simple");
    assert_eq!(se_y.as_rational(), None);
    assert_eq!(se_y.as_constant(), None);
    assert!(!se_y.is_one());
    assert!(y_fn.is_integral().expect("y is integral over Fq[x]"));
    let inv_x = herm.field().x().unwrap().inv().unwrap();
    assert!(!inv_x.is_integral().expect("1/x not integral"));

    // Function::pow negative & zero & division by zero & as_constant / is_constant!
    let hff = herm.field();
    let h_zero = hff.zero().expect("0");
    let h_one = hff.one().expect("1");
    assert!(h_one.is_one());
    assert_eq!(h_one.as_constant(), Some(Elem::<Gf4>::ONE));
    assert_eq!(h_zero.as_constant(), Some(Elem::<Gf4>::ZERO));
    assert_eq!(y_fn.as_constant(), None);
    assert_eq!(h_zero.inv(), Err(Error::DivisionByZero));
    assert_eq!(h_one.div(&h_zero), Err(Error::DivisionByZero));
    assert_eq!(h_zero.pow(-1), Err(Error::DivisionByZero));
    assert_eq!(y_fn.pow(0).expect("y^0"), h_one);
    assert_eq!(y_fn.pow(-1).expect("y^-1").mul(&y_fn).expect("1"), h_one);
    assert_eq!(
        h_zero.principal_divisor(limits),
        Err(Error::ZeroPrincipalDivisor)
    );
    assert!(!format!("{y_fn:?}").is_empty());

    // 3. RationalField Function::principal_divisor, is_integral, pow, div, uniformizer, canonical_divisor
    let rf = RationalField::<Fp5>::new().expect("P^1 F5");
    assert_eq!(rf, rf.clone());
    assert!(!format!("{rf:?}").is_empty());
    assert!(matches!(
        rf.place_over(&Polynomial::one().unwrap()),
        Err(Error::InvalidPolynomial { .. })
    ));
    let rff = FunctionField::from(rf.clone());
    assert_eq!(rff.extension_degree(), 1);
    assert!(!format!("{rff:?}").is_empty());
    let rx_fn = rff.x().expect("x");
    assert!(rx_fn.is_integral().expect("x integral"));
    assert!(
        !rx_fn
            .inv()
            .unwrap()
            .is_integral()
            .expect("1/x not integral")
    );
    let p_div = rx_fn.principal_divisor(limits).expect("(x)");
    assert_eq!(p_div.degree().expect("deg"), 0);
    let can_r = rff.canonical_divisor().expect("W_x on P^1");
    assert_eq!(can_r.degree().expect("deg"), -2);
    let u_inf_r = rff
        .uniformizer(rf.infinite_place().as_place())
        .expect("1/x");
    assert_eq!(
        u_inf_r
            .valuation(rf.infinite_place().as_place())
            .expect("v"),
        Valuation::Finite(1)
    );
}

#[test]
fn places_divisors_and_field_unified_edges() {
    let limits = Limits::default();
    // Valuation & PlaceValue helper methods
    assert_eq!(Valuation::Finite(-3).finite(), Some(-3));
    assert_eq!(Valuation::Infinity.finite(), None);
    assert!(Valuation::Infinity.is_infinity());
    assert!(!Valuation::Finite(0).is_infinity());
    assert_eq!(Valuation::Finite(-3).pole_order(), 3);
    assert_eq!(Valuation::Finite(2).pole_order(), 0);
    assert_eq!(Valuation::Infinity.pole_order(), 0);

    let pv_fin = PlaceValue::Finite(42_u32);
    let pv_pole: PlaceValue<u32> = PlaceValue::Pole;
    assert_eq!(pv_fin.as_finite(), Some(&42));
    assert_eq!(pv_pole.as_finite(), None);
    assert!(pv_fin.is_finite());
    assert!(!pv_fin.is_pole());
    assert!(pv_pole.is_pole());
    assert_eq!(pv_fin.map(|v| v + 1), PlaceValue::Finite(43));
    assert_eq!(pv_pole.map(|v| v + 1), PlaceValue::Pole);

    // Places, RationalPlace, Divisor helpers
    let herm = hermitian::<Gf4>(limits).expect("Hermitian GF4");
    let ff = herm.field();
    let p_inf = herm.distinguished_pole().expect("P_inf").clone();
    let p_inf_pl = p_inf.clone().into_place();
    assert!(p_inf_pl.is_rational());
    assert!(p_inf_pl.same_field(p_inf.as_place()));
    assert!(!format!("{p_inf_pl:?}").is_empty());
    let aff = ff.places_above_x(Elem::<Gf4>::ZERO).expect("x=0");
    assert_ne!(aff[0].cmp_in_field(&p_inf_pl), core::cmp::Ordering::Equal);
    assert!(ff.owns_function(&ff.one().unwrap()));

    // places_over error cases (zero, constant, reducible)
    assert!(matches!(
        ff.places_over(&Polynomial::zero(), limits),
        Err(Error::InvalidPolynomial { .. })
    ));
    assert!(matches!(
        ff.places_over(&Polynomial::one().unwrap(), limits),
        Err(Error::InvalidPolynomial { .. })
    ));
    // x^2 + x = x(x + 1) is reducible!
    assert!(matches!(
        ff.places_over(&poly_idx::<Gf4>(&[0, 1, 1]), limits),
        Err(Error::InvalidPolynomial { .. })
    ));
    // places_of_degree(0) rejected
    assert!(matches!(
        ff.places_of_degree(0, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));

    // Divisor helpers
    let d0 = Divisor::zero(ff);
    let d1 = Divisor::from_place(p_inf_pl.clone(), 2);
    let d2 = Divisor::from_place(aff[0].clone(), -1);
    let d3 = d1.add(&d2).expect("add");
    assert_eq!(d3.support_len(), 2);
    assert_eq!(d3.support().count(), 2);
    assert!(d3.same_field(&d0));
    assert!(d3.owns_place(&p_inf_pl));
    assert!(!format!("{d3:?}").is_empty());
    assert_eq!(d3.scale(0).expect("scale 0"), d0);
    assert_eq!(d3.sub(&d3).expect("d3-d3"), d0);

    // Uniformizer at finite AND infinite simple places!
    let u_fin = ff.uniformizer(&aff[0]).expect("u fin");
    assert_eq!(u_fin.valuation(&aff[0]).expect("v"), Valuation::Finite(1));
    let u_inf = ff.uniformizer(&p_inf_pl).expect("u inf");
    assert_eq!(u_inf.valuation(&p_inf_pl).expect("v"), Valuation::Finite(1));
}

#[test]
fn differentials_and_differential_spaces_full() {
    let limits = Limits::default();
    let herm = hermitian::<Gf4>(limits).expect("Hermitian GF4");
    let ff = herm.field();
    let p_inf = herm.distinguished_pole().expect("P_inf").clone();
    let aff: Vec<_> = ff
        .rational_places(limits)
        .expect("places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();

    let om0 = Differential::zero(ff).expect("0 dx");
    assert!(om0.is_zero());
    assert_eq!(om0.field(), ff.clone());
    assert_eq!(om0, om0.clone());
    assert_eq!(om0.divisor(limits), Err(Error::ZeroPrincipalDivisor));
    assert_eq!(
        om0.residue_at_rational(&p_inf).expect("0 res"),
        Elem::<Gf4>::ZERO
    );

    let dx = ff.differential(ff.one().expect("1"));
    let x = ff.x().expect("x");
    let x_dx = dx.mul_function(&x).expect("x dx");
    let sum = x_dx.add(&dx).expect("sum");
    assert_eq!(sum.sub(&dx).expect("sub"), x_dx);
    assert_eq!(dx.neg().add(&dx).expect("0"), om0);
    assert_eq!(dx.scale(Elem::<Gf4>::ZERO), om0);

    // DifferentialSpace Omega(0) has dim == g == 1 on Hermitian GF(4)!
    let omega0 = ff
        .differential_space(&Divisor::zero(ff), limits)
        .expect("Omega(0)");
    assert_eq!(omega0.dimension(), 1);
    assert_eq!(*omega0.field(), *ff);
    assert_eq!(omega0.divisor(), &Divisor::zero(ff));
    assert_eq!(omega0.basis().len(), 1);
    assert!(!format!("{omega0:?}").is_empty());
    let b0 = &omega0.basis()[0];
    let coords = omega0
        .coordinates_of(b0)
        .expect("coords")
        .expect("in Omega(0)");
    assert_eq!(omega0.reconstruct(&coords).expect("reconstruct"), *b0);
    // Differential with poles outside Omega(0) returns Ok(None)
    let pole_diff = ff.differential(x.inv().expect("1/x"));
    assert_eq!(omega0.coordinates_of(&pole_diff).expect("outside"), None);

    // SimplePoleDifferential error paths + fallback path (including P_inf!)
    assert!(matches!(
        SimplePoleDifferential::new(dx.clone(), Vec::new(), limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        SimplePoleDifferential::new(dx.clone(), vec![aff[0].clone(), aff[0].clone()], limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        SimplePoleDifferential::new(dx.clone(), vec![aff[0].clone()], limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        SimplePoleDifferential::from_rational_places(ff, Vec::new(), limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    // Fallback path: include ramified P_inf in `places` so fast_eligible is false!
    let sp_fallback = SimplePoleDifferential::from_rational_places(
        ff,
        vec![p_inf.clone(), aff[0].clone()],
        limits,
    )
    .expect("fallback simple pole diff");
    assert_eq!(sp_fallback.places().len(), 2);
    assert_eq!(sp_fallback.residues().len(), 2);
    assert_eq!(sp_fallback.divisor().degree().expect("deg"), 0);
    assert!(!format!("{sp_fallback:?}").is_empty());
    assert!(!sp_fallback.residues()[0].is_zero());
    let _ = sp_fallback.differential();
}

#[test]
fn curves_constructors_errors_and_families() {
    let limits = Limits::default();

    // Curve & Family & AdditiveFibres accessors/Debug
    let p1 = projective_line::<Gf4>().expect("P^1");
    assert_eq!(p1.family(), Family::ProjectiveLine);
    assert_eq!(p1.genus(), 0);
    assert!(!format!("{p1:?}").is_empty());
    let herm = hermitian::<Gf4>(limits).expect("Hermitian GF4");
    let fibres = AdditiveFibres::from_field(herm.field(), limits).expect("fibres");
    assert_eq!(fibres.fibre_count(), 4);
    assert_eq!(fibres.total_places(), 8);
    assert!(!format!("{fibres:?}").is_empty());
    assert_eq!(fibres.fibre(0).len(), 2);

    // elliptic: singular (delta == 0)
    assert!(matches!(
        elliptic::<Fp5>(
            Elem::<Fp5>::ZERO,
            Elem::<Fp5>::ZERO,
            Elem::<Fp5>::ZERO,
            Elem::<Fp5>::ZERO,
            Elem::<Fp5>::ZERO,
            limits,
        ),
        Err(Error::SingularModel { .. })
    ));

    // hyperelliptic: degree too low, singular affine model, AND char-2 nonzero h(x) = x + 1!
    let hyp_char2 = hyperelliptic::<Gf4>(
        poly_idx::<Gf4>(&[1, 1]),
        poly_idx::<Gf4>(&[1, 0, 0, 0, 0, 1]),
        limits,
    )
    .expect("char-2 hyperelliptic y^2 + (x+1)y = x^5 + 1");
    assert_eq!(hyp_char2.genus(), 2);
    // Also Kummer tower over Gf4 (degree 3, gcd(3, 2) = 1: x_1^3 = x_0^2 + x_0, genus 1)
    // so <Gf4> exercises Artin-Schreier, Kummer (ramified & unramified), AND General!
    let kum_gf4_step =
        TowerStep::<Gf4>::kummer(3, poly_idx::<Gf4>(&[0, 1, 1]), Polynomial::one().unwrap())
            .expect("Kummer deg 3 over GF4");
    let kum_gf4_tw = RecursiveTower::new(vec![kum_gf4_step], limits).expect("Kummer GF4 tower");
    assert_eq!(kum_gf4_tw.genus(), 1);
    let kum_gf4_ff = kum_gf4_tw.as_function_field();
    let kum_inf = kum_gf4_ff.infinite_places()[0].clone();
    let kum_rr = kum_gf4_ff
        .riemann_roch_space(&Divisor::from_place(kum_inf, 4), limits)
        .expect("Kummer GF4 RR");
    assert_eq!(kum_rr.dimension(), 4);

    assert!(matches!(
        hyperelliptic::<Fp5>(Polynomial::zero(), poly_u64::<Fp5>(&[1, 1, 1]), limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        hyperelliptic::<Fp5>(Polynomial::zero(), poly_u64::<Fp5>(&[0, 0, 1, 1]), limits),
        Err(Error::SingularModel { .. })
    ));

    // c_ab: invalid (a, b), wrong y-deg, exceeding weight, missing terms, singular
    let valid_cab_eq = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[1, 0, 0, 1]),
        Polynomial::zero(),
        Polynomial::one().unwrap(),
    ]);
    assert!(matches!(
        c_ab(valid_cab_eq.clone(), 1, 3, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        c_ab(valid_cab_eq.clone(), 2, 4, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        c_ab(valid_cab_eq.clone(), 3, 2, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    let overweight = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[1, 0, 0, 1]),
        poly_u64::<Fp5>(&[0, 0, 1]), // weight 2*2 + 3*1 = 7 > 6
        Polynomial::one().unwrap(),
    ]);
    assert!(matches!(
        c_ab(overweight, 2, 3, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    let missing_xb = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[1, 1]),
        Polynomial::zero(),
        Polynomial::one().unwrap(),
    ]);
    assert!(matches!(
        c_ab(missing_xb, 2, 3, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    // Nodal y^2 - x^3 - x^2 = 0 has genus 0 < (2-1)(3-1)/2 = 1 -> SingularModel!
    let singular_cab = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[0, 0, 4, 4]),
        Polynomial::zero(),
        Polynomial::one().unwrap(),
    ]);
    assert!(matches!(
        c_ab(singular_cab, 2, 3, limits),
        Err(Error::SingularModel { .. })
    ));

    // artin_schreier errors
    assert!(matches!(
        artin_schreier::<Gf4>(3, poly_idx::<Gf4>(&[0, 1]), limits),
        Err(Error::UnsupportedField { .. })
    ));
    assert!(matches!(
        artin_schreier::<Gf4>(2, Polynomial::zero(), limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        artin_schreier::<Gf4>(2, poly_idx::<Gf4>(&[1, 0, 1]), limits),
        Err(Error::InvalidCurveParameters { .. })
    ));

    // kummer errors
    assert!(matches!(
        kummer::<Fp5>(1, poly_u64::<Fp5>(&[1, 1]), limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        kummer::<Fp5>(5, poly_u64::<Fp5>(&[1, 1]), limits),
        Err(Error::UnsupportedField { .. })
    ));
    assert!(matches!(
        kummer::<Fp5>(2, Polynomial::one().unwrap(), limits),
        Err(Error::InvalidCurveParameters { .. })
    ));

    // hermitian, norm_trace, suzuki, klein_quartic, GS wild/tame errors
    assert!(matches!(
        hermitian::<Gf8>(limits),
        Err(Error::UnsupportedField { .. })
    ));
    assert!(matches!(
        norm_trace::<Gf8>(1, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        norm_trace::<Gf8>(2, limits),
        Err(Error::UnsupportedField { .. })
    ));
    assert!(matches!(
        suzuki::<Gf4>(limits),
        Err(Error::UnsupportedField { .. })
    ));
    assert!(matches!(
        suzuki::<Fp5>(limits),
        Err(Error::UnsupportedField { .. })
    ));
    assert!(matches!(
        klein_quartic::<Fp7>(limits),
        Err(Error::UnsupportedField { .. })
    ));
    assert!(matches!(
        garcia_stichtenoth_wild::<Gf4>(0, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        garcia_stichtenoth_wild::<Gf8>(1, limits),
        Err(Error::UnsupportedField { .. })
    ));
    assert!(matches!(
        garcia_stichtenoth_tame::<Fp5>(0, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        garcia_stichtenoth_tame::<Gf4>(1, limits),
        Err(Error::UnsupportedField { .. })
    ));
}

#[test]
fn general_and_kummer_towers_and_finite_oracle_places() {
    let limits = Limits::default();

    // 1. TowerStep validation errors & from_bivariate auto-detection
    assert!(matches!(
        TowerStep::<Gf4>::artin_schreier(3, Polynomial::one().unwrap(), Polynomial::one().unwrap()),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        TowerStep::<Gf4>::artin_schreier(2, Polynomial::one().unwrap(), Polynomial::zero()),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        TowerStep::<Fp5>::kummer(1, Polynomial::one().unwrap(), Polynomial::one().unwrap()),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        TowerStep::<Fp5>::kummer(5, Polynomial::one().unwrap(), Polynomial::one().unwrap()),
        Err(Error::Inseparable)
    ));
    assert!(matches!(
        TowerStep::<Fp5>::kummer(2, Polynomial::one().unwrap(), Polynomial::zero()),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        TowerStep::<Gf4>::from_bivariate(BivariatePolynomial::zero()),
        Err(Error::InvalidPolynomial { .. })
    ));
    assert!(matches!(
        TowerStep::<Gf4>::from_bivariate(BivariatePolynomial::from_y_coefficients(vec![
            Polynomial::one().unwrap()
        ])),
        Err(Error::InvalidPolynomial { .. })
    ));
    assert!(matches!(
        TowerStep::<Gf4>::from_relative_polynomial(Vec::new()),
        Err(Error::InvalidPolynomial { .. })
    ));
    assert!(matches!(
        RecursiveTower::<Gf4>::new(Vec::new(), limits),
        Err(Error::InvalidTower { .. })
    ));

    // from_bivariate recognizes Artin-Schreier AND Kummer AND general steps!
    let as_biv = BivariatePolynomial::from_y_coefficients(vec![
        poly_idx::<Gf4>(&[0, 0, 1]),
        poly_idx::<Gf4>(&[1, 1]),
        poly_idx::<Gf4>(&[1, 1]),
    ]);
    let st_as = TowerStep::from_bivariate(as_biv).expect("AS from biv");
    assert_eq!(st_as.degree(), 2);

    let kum_biv = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[4, 0, 4]), // -(x^2 + 1)
        Polynomial::zero(),
        poly_u64::<Fp5>(&[0, 2]), // 2x
    ]);
    let st_kum = TowerStep::from_bivariate(kum_biv).expect("Kummer from biv");
    assert_eq!(st_kum.degree(), 2);
    let kum_tower = RecursiveTower::new(vec![st_kum], limits).expect("tame tower via biv");
    assert_eq!(kum_tower.genus(), 1);
    assert_eq!(kum_tower.step_degrees(), vec![2]);
    assert_eq!(kum_tower, kum_tower.clone());
    assert!(!format!("{kum_tower:?}").is_empty());

    // General monic relative step: height-1 unramified-at-0/inf? Let's test a
    // clean Artin-Schreier level 1 + General unramified level 2 (x_2^2 + x_2 + (1/(x_0^2+x_0+1)) = 0?
    // Even simpler: x_2^2 + c1*x_2 + c0 = 0 over F5 where c0, c1 are regular at infinity & ramified primes!
    // Wait: x_1^2 = x_0^3 + 1 over F5 (elliptic, ramified at inf & x^3 + 1) —
    // AND a general unramified step: x_2^2 + x_2 + (x_1^0 * 1) = 0 (wait, constant ext! Instead use
    // c_1 = 1, c_0 = 1/(x_0^2 + 2) which is regular at infinity, x_0 = 0, and x_0^3 + 1 = 0,
    // wait: x_0^2 + 2 is irreducible over F5, so at x_0^2 + 2 it would have a pole!
    // For a globally unramified general step, use a degree-1 general step x_2 + x_1 = 0,
    // which exercises General step compilation, General trace-dual Gram inversion,
    // General split_tower_fibre, General lift_general_unramified, AND General RR!)
    let c_gs = garcia_stichtenoth_wild::<Gf4>(2, limits).expect("GS96 h=2");
    let ff_gs = c_gs.field();
    let tw_gs = ff_gs.as_tower().expect("tower");

    // Test TowerElement & RecursiveTower::from_element + wrong-height rejection!
    let te1 = TowerElement::<Gf4>::one(2).expect("1");
    assert!(te1.is_one());
    assert_eq!(
        te1.as_rational(),
        Some(&RationalFunction::<Gf4>::one().unwrap())
    );
    assert!(tw_gs.from_element(te1).expect("from_elem").is_one());
    assert!(matches!(
        tw_gs.from_element(TowerElement::<Gf4>::one(1).unwrap()),
        Err(Error::InvalidPolynomial { .. })
    ));
    // Pullback / pushforward at top level (identity)
    let p_inf = c_gs.distinguished_pole().expect("P_inf").as_place().clone();
    let d_top = Divisor::from_place(p_inf.clone(), 4);
    assert_eq!(
        tw_gs.pullback_divisor(2, &d_top, limits).expect("id pb"),
        d_top
    );
    assert_eq!(
        tw_gs.pushforward_divisor(2, &d_top, limits).expect("id pf"),
        d_top
    );

    // Higher-degree base prime in GS96 height-2 tower (p(x) = x^2 + x + alpha over GF4, irreducible!)
    let alpha = Elem::<Gf4>::from_index(2).expect("alpha");
    let p_irred = Polynomial::from_coefficients(&[alpha, Elem::<Gf4>::ONE, Elem::<Gf4>::ONE])
        .expect("irred deg 2");
    let fibre_deg2 = ff_gs
        .places_over(&p_irred, limits)
        .expect("tower deg2 fibre");
    assert!(!fibre_deg2.is_empty());
    let deg_sum: usize = fibre_deg2
        .iter()
        .map(|p| p.degree() * p.ramification_index())
        .sum();
    // [K_2 : K_0] * deg(p_irred) = 4 * 2 = 8!
    assert_eq!(deg_sum, 8);
    // Evaluate and value tower generator x_2 at a higher-degree tower place!
    let x2_fn = tw_gs.generator(2).expect("x_2");
    let _ = x2_fn
        .valuation(&fibre_deg2[0])
        .expect("v at deg2 tower place");
    let _ = x2_fn
        .evaluate(&fibre_deg2[0])
        .expect("eval at deg2 tower place");

    // Tower principal_divisor (exercises tower_element_norm + tower_matrix_det!),
    // canonical_divisor, uniformizer, expand, Differential residue on GS96 height 2!
    let x1_fn = tw_gs.generator(1).expect("x_1");
    let pr_x1 = x1_fn.principal_divisor(limits).expect("(x_1)");
    assert_eq!(pr_x1.degree().expect("deg(x_1)"), 0);
    let pr_x2 = x2_fn.principal_divisor(limits).expect("(x_2)");
    assert_eq!(pr_x2.degree().expect("deg(x_2)"), 0);
    let can_gs = ff_gs.canonical_divisor().expect("W_x GS96 h=2");
    assert_eq!(can_gs.degree().expect("deg W_x"), 2 * 3 - 2);
    let u_gs_inf = ff_gs.uniformizer(&p_inf).expect("u inf GS96");
    assert_eq!(u_gs_inf.valuation(&p_inf).expect("v"), Valuation::Finite(1));
    let fibre_x0 = ff_gs.places_above_x(Elem::<Gf4>::ZERO).expect("x0=0");
    let u_gs_fin = ff_gs.uniformizer(&fibre_x0[0]).expect("u fin GS96");
    assert_eq!(
        u_gs_fin.valuation(&fibre_x0[0]).expect("v"),
        Valuation::Finite(1)
    );
    let param_gs = ff_gs
        .canonical_parameter(&p_inf.as_rational().expect("rat"))
        .expect("param_gs");
    let jet_gs = x2_fn.expand(&param_gs, 3).expect("tower jet");
    assert_eq!(jet_gs.valuation(), Some(-1));

    // Differential residue on GS96 tower!
    let om_gs = ff_gs.differential(ff_gs.one().expect("1"));
    let _ = om_gs.residue(&p_inf).expect("tower diff res");

    // General step tower:
    // (a) ramified general step is cleanly rejected with InvalidTower;
    // (b) regular general step x_2^2 + x_2 + alpha = 0 on top of GS96 level 1
    //     exercises General compilation, General trace-dual Gram inversion,
    //     General split_tower_fibre, General expand_tower_generators, and General RR!
    let gs_step =
        TowerStep::<Gf4>::artin_schreier(2, poly_idx::<Gf4>(&[0, 0, 1]), poly_idx::<Gf4>(&[1, 1]))
            .expect("gs step 1");
    let x1_l1 = TowerElement::<Gf4>::generator(1, 1).expect("x1");
    let ram_gen_step = TowerStep::from_relative_polynomial(vec![x1_l1]).expect("ram gen step");
    assert_eq!(ram_gen_step.degree(), 1);
    assert!(matches!(
        RecursiveTower::new(vec![gs_step.clone(), ram_gen_step], limits),
        Err(Error::InvalidTower { level: 2, .. })
    ));

    let c0_gen = TowerElement::<Gf4>::constant(1, alpha).expect("alpha");
    let c1_gen = TowerElement::<Gf4>::one(1).expect("1");
    let gen_step = TowerStep::from_relative_polynomial(vec![c0_gen, c1_gen]).expect("gen step");
    assert_eq!(gen_step.degree(), 2);
    let mixed_tw = RecursiveTower::new(vec![gs_step, gen_step], limits).expect("mixed tower");
    assert_eq!(mixed_tw.genus(), 1);
    let m_ff = mixed_tw.as_function_field();
    let m_inf = m_ff.infinite_places()[0].clone();
    let m_rr = m_ff
        .riemann_roch_space(&Divisor::from_place(m_inf, 4), limits)
        .expect("mixed RR");
    assert!(m_rr.dimension() >= 4);

    // Finite-place tower divisor cross-checked against `force_product_hess_tower`
    // (exercises `match_tower_place_to_simple_prime` with multiple candidate primes!)
    #[cfg(feature = "internals")]
    {
        let p_fin0 = fibre_x0[0].clone();
        let div_mix = Divisor::from_terms(ff_gs, vec![(p_inf.clone(), 4), (p_fin0, 2)])
            .expect("mixed divisor");
        let r_mix = ff_gs.riemann_roch_space(&div_mix, limits).expect("rel mix");
        let h_mix = funcfield::internals::force_product_hess_tower(&tw_gs, &div_mix, limits)
            .expect("hess mix");
        assert_eq!(r_mix.dimension(), h_mix.dimension());
        assert_eq!(r_mix.basis(), h_mix.basis());
    }

    // Tower `is_integral()` (zero, integral x_0, non-integral x_2 with pole over x_0=0, x_1=1)!
    assert!(ff_gs.zero().unwrap().is_integral().expect("0 integral"));
    assert!(ff_gs.x().unwrap().is_integral().expect("x_0 integral"));
    assert!(!x2_fn.is_integral().expect("x_2 not integral"));

    // Tower uniformizer Bezout fallback (`e_tot = 2`, `v(x_1) = -3`, `gcd(2, -3) = 1`)
    // on y^2 + y = x^3 over GF(4)!
    let as_cub = TowerStep::<Gf4>::artin_schreier(
        2,
        poly_idx::<Gf4>(&[0, 0, 0, 1]),
        Polynomial::one().unwrap(),
    )
    .expect("y^2 + y = x^3");
    let tw_cub = RecursiveTower::new(vec![as_cub], limits).expect("cub tower");
    let ff_cub = tw_cub.as_function_field();
    let inf_cub = ff_cub.infinite_places()[0].clone();
    let u_cub = ff_cub.uniformizer(&inf_cub).expect("bezout uniformizer");
    assert_eq!(
        u_cub.valuation(&inf_cub).expect("v=1"),
        Valuation::Finite(1)
    );
    // Also exercise non-Newton `expand_window_into` at ramified infinite place!
    let mut ws_cub = ExpansionWorkspace::<Gf4>::new();
    let param_cub = ff_cub
        .canonical_parameter(&inf_cub.as_rational().expect("rat"))
        .expect("param");
    let mut win_cub = vec![Elem::<Gf4>::ZERO; 5];
    tw_cub
        .generator(1)
        .expect("x1")
        .expand_window_into(&param_cub, -3, 2, &mut ws_cub, &mut win_cub)
        .expect("non-newton window ok");
    assert!(!win_cub[0].is_zero());
    let mut win_bad = vec![Elem::<Gf4>::ZERO; 3];
    assert!(matches!(
        tw_cub.generator(1).expect("x1").expand_window_into(
            &param_cub,
            -1,
            2,
            &mut ws_cub,
            &mut win_bad
        ),
        Err(Error::InvalidCurveParameters { .. })
    ));

    // Sole-prime negative divisor coefficient on a SimpleExtension (exercises
    // `order::scale_ideal_by_poly_power` with exp > 0!)
    let ell5 = elliptic::<Fp5>(
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ONE,
        limits,
    )
    .expect("y^2 = x^3 + 1 / F5");
    let ff5 = ell5.field();
    let inf5 = ell5.distinguished_pole().expect("inf").as_place().clone();
    // x = 4 (= -1 mod 5) is a root of x^3 + 1 = 0 => sole ramified place in fibre!
    let fin_ram5 = ff5
        .places_above_x(Elem::<Fp5>::from_residue(4).unwrap())
        .expect("x=-1");
    assert_eq!(fin_ram5.len(), 1);
    let div_neg_sole =
        Divisor::from_terms(ff5, vec![(inf5, 6), (fin_ram5[0].clone(), -2)]).expect("div neg sole");
    let sp_neg_sole = ff5
        .riemann_roch_space(&div_neg_sole, limits)
        .expect("RR with negative sole-prime coeff");
    assert_eq!(sp_neg_sole.dimension(), 4);
}

#[test]
fn pass_b_deep_branch_coverage() {
    let limits = Limits::default();
    let alpha = Elem::<Gf4>::from_index(2).expect("alpha");

    // 1. Split-at-infinity tower x_1^2 + x_1 = 1 / x_0^3 over GF(4) (genus 1, 2 rational places at inf)
    //    cross-checked against `force_product_hess_tower` (is_inf == true, candidates.len() == 2)!
    let split_inf_step = TowerStep::<Gf4>::artin_schreier(
        2,
        Polynomial::one().unwrap(),
        poly_idx::<Gf4>(&[0, 0, 0, 1]),
    )
    .expect("split-inf AS step");
    let split_inf_tw = RecursiveTower::new(vec![split_inf_step], limits).expect("split-inf tower");
    assert_eq!(split_inf_tw.genus(), 1);
    let split_inf_ff = split_inf_tw.as_function_field();
    let infs = split_inf_ff.infinite_places();
    assert_eq!(infs.len(), 2);
    let div_split_inf = Divisor::from_terms(
        &split_inf_ff,
        vec![(infs[0].clone(), 3), (infs[1].clone(), 2)],
    )
    .expect("split inf divisor");
    let rr_split_inf = split_inf_ff
        .riemann_roch_space(&div_split_inf, limits)
        .expect("split inf RR");
    assert_eq!(rr_split_inf.dimension(), 5);
    #[cfg(feature = "internals")]
    {
        let h_split_inf =
            funcfield::internals::force_product_hess_tower(&split_inf_tw, &div_split_inf, limits)
                .expect("hess split inf");
        assert_eq!(rr_split_inf.dimension(), h_split_inf.dimension());
        assert_eq!(rr_split_inf.basis(), h_split_inf.basis());
    }

    // 2. embed_step_history with f_rel = 2 > 1 on GS96 height 2 + General step x_3^2 + x_3 + alpha = 0
    //    (embeds Unramified, ConditionedUnramified at x0=0/x1=1, AND RamifiedArtinSchreier at x0=1)!
    let gs_step =
        TowerStep::<Gf4>::artin_schreier(2, poly_idx::<Gf4>(&[0, 0, 1]), poly_idx::<Gf4>(&[1, 1]))
            .expect("gs step");
    let gen_step_l2 = TowerStep::from_relative_polynomial(vec![
        TowerElement::<Gf4>::constant(2, alpha).expect("alpha"),
        TowerElement::<Gf4>::one(2).expect("1"),
    ])
    .expect("gen step l2");
    let gs3_mixed =
        RecursiveTower::new(vec![gs_step.clone(), gs_step.clone(), gen_step_l2], limits)
            .expect("gs2 + gen f_rel=2");
    let gs3_ff = gs3_mixed.as_function_field();
    let gs3_x0 = gs3_ff.places_above_x(Elem::<Gf4>::ZERO).expect("x0=0");
    let gs3_x1 = gs3_ff.places_above_x(Elem::<Gf4>::ONE).expect("x0=1");
    assert!(!gs3_x0.is_empty());
    assert!(!gs3_x1.is_empty());
    let gs3_g2 = gs3_mixed.generator(2).expect("x_2");
    let _ = gs3_g2
        .evaluate(&gs3_x0[0])
        .expect("eval conditioned f_rel=2");
    let _ = gs3_g2.evaluate(&gs3_x1[0]).expect("eval ramified f_rel=2");
    // Wrong-height General step rejected cleanly by compile_tower_steps!
    let bad_height_step = TowerStep::from_relative_polynomial(vec![
        TowerElement::<Gf4>::constant(0, alpha).expect("h0"),
        TowerElement::<Gf4>::one(0).expect("h0 1"),
    ])
    .expect("h0 gen step");
    assert!(matches!(
        RecursiveTower::new(vec![gs_step, bad_height_step], limits),
        Err(Error::InvalidTower { level: 2, .. })
    ));

    // 3. Kummer tower over GF(4): x_1^3 = x_0^2 + x_0 (gcd(3, 2) = 1)
    //    unramified at x_0 = alpha (alpha^2 + alpha = 1 -> 3 rational places),
    //    ramified at x_0 = 0 (e = 3, valuation_gen = 1 -> direct uniformizer hit!).
    let kum_step =
        TowerStep::<Gf4>::kummer(3, poly_idx::<Gf4>(&[0, 1, 1]), Polynomial::one().unwrap())
            .expect("Kummer GF4 step");
    let kum_tw = RecursiveTower::new(vec![kum_step], limits).expect("Kummer GF4");
    let kum_ff = kum_tw.as_function_field();
    let kum_x1 = kum_tw.generator(1).expect("x_1");
    let kum_unram = kum_ff.places_above_x(alpha).expect("x0=alpha");
    assert_eq!(kum_unram.len(), 3);
    for pl in &kum_unram {
        let rp = pl.as_rational().expect("rational");
        let val = kum_x1.evaluate_rational(&rp).expect("eval");
        assert!(val.is_finite());
        let param = kum_ff.canonical_parameter(&rp).expect("param");
        let jet = kum_x1.expand(&param, 4).expect("kummer unram jet");
        assert_eq!(jet.valuation(), Some(0));
    }
    let kum_ram0 = kum_ff.places_above_x(Elem::<Gf4>::ZERO).expect("x0=0");
    assert_eq!(kum_ram0.len(), 1);
    assert_eq!(kum_ram0[0].ramification_index(), 3);
    let u_kum0 = kum_ff.uniformizer(&kum_ram0[0]).expect("u at kum x0=0");
    assert_eq!(
        u_kum0.valuation(&kum_ram0[0]).expect("v=1"),
        Valuation::Finite(1)
    );
    let param_kum0 = kum_ff
        .canonical_parameter(&kum_ram0[0].as_rational().expect("rat"))
        .expect("param kum0");
    let jet_kum0 = kum_x1.expand(&param_kum0, 5).expect("kummer ram jet");
    assert_eq!(jet_kum0.valuation(), Some(1));
    // Function::pow(-2), as_rational/as_simple/as_tower, and Tower is_integral with nontrivial denom!
    assert!(kum_x1.as_tower().is_some());
    assert!(kum_x1.as_rational().is_none());
    assert!(kum_x1.as_simple().is_none());
    let x1_neg2 = kum_x1.pow(-2).expect("x1^-2");
    assert_eq!(
        x1_neg2.mul(&kum_x1.pow(2).unwrap()).unwrap(),
        kum_ff.one().unwrap()
    );
    let x0_plus_alpha = kum_ff
        .x()
        .unwrap()
        .add(&kum_ff.constant(alpha).unwrap())
        .unwrap();
    let inv_x0_alpha = x0_plus_alpha.inv().expect("1/(x0+alpha)");
    assert!(!inv_x0_alpha.is_integral().expect("pole at x0=alpha"));

    // 4. order.rs: evaluate_omega_at_prime with rem_vd > 0 (Cohen beta-step loop)!
    //    On Hermitian GF(4) (y^2 + y = x^3), at P = (0, 0): v(x)=1, v(y)=3, so
    //    v(y / x^3) = 0 with w_num = y (not div by x) and w_den = x^3 (rem_vd = 3)!
    //    Since y(y+1) = x^3, y / x^3 = 1 / (y + 1) evaluates to 1 at (0, 0).
    let herm = hermitian::<Gf4>(limits).expect("Hermitian GF4");
    let hff = herm.field();
    let hx = hff.x().expect("x");
    let hy = hff.as_simple().expect("simple").y().expect("y");
    assert!(hy.as_simple().is_some());
    assert!(hy.as_rational().is_none());
    assert!(hy.as_tower().is_none());
    let x0_places = hff.places_above_x(Elem::<Gf4>::ZERO).expect("x=0");
    let p00 = x0_places
        .iter()
        .find(|p| hy.valuation(p).unwrap() == Valuation::Finite(3))
        .expect("(0,0)")
        .clone();
    let y_over_x3 = hy.div(&hx.pow(3).unwrap()).expect("y/x^3");
    assert_eq!(
        y_over_x3
            .evaluate_rational(&p00.as_rational().unwrap())
            .expect("eval y/x^3"),
        PlaceValue::Finite(Elem::<Gf4>::ONE)
    );
    let y_over_x4 = hy.div(&hx.pow(4).unwrap()).expect("y/x^4");
    assert_eq!(
        y_over_x4
            .evaluate_rational(&p00.as_rational().unwrap())
            .expect("eval y/x^4"),
        PlaceValue::Pole
    );
    let y_over_x2 = hy.div(&hx.pow(2).unwrap()).expect("y/x^2");
    assert_eq!(
        y_over_x2
            .evaluate_rational(&p00.as_rational().unwrap())
            .expect("eval y/x^2"),
        PlaceValue::Finite(Elem::<Gf4>::ZERO)
    );
    // SimpleExtension principal_divisor with nontrivial denominator: y / (x + 1)
    let y_over_xp1 = hy
        .div(&hx.add(&hff.one().unwrap()).unwrap())
        .expect("y/(x+1)");
    let pr_frac = y_over_xp1.principal_divisor(limits).expect("(y/(x+1))");
    assert_eq!(pr_frac.degree().expect("deg"), 0);
    // SimpleExtension expand at P_inf, custom parameter, and expand_into(zero)!
    let p_inf = herm.distinguished_pole().expect("P_inf").clone();
    let param_inf = hff.canonical_parameter(&p_inf).expect("param P_inf");
    let jet_y_inf = hy.expand(&param_inf, 2).expect("y at P_inf");
    assert_eq!(jet_y_inf.valuation(), Some(-3));
    let mut ws = ExpansionWorkspace::<Gf4>::new();
    let mut out_jet = LaurentJet::zero(param_inf.clone(), 0, 4);
    hff.zero()
        .unwrap()
        .expand_into(&param_inf, 4, &mut ws, &mut out_jet)
        .expect("zero expand_into");
    assert!(out_jet.is_zero_to_cutoff());
    // Reusing `out_jet` across a DIFFERENT LocalParameter (p00)!
    let rp00 = p00.as_rational().unwrap();
    let param_00 = hff.canonical_parameter(&rp00).expect("param p00");
    hy.expand_into(&param_00, 6, &mut ws, &mut out_jet)
        .expect("reuse out_jet on new param");
    assert_eq!(out_jet.valuation(), Some(3));
    // Custom uniformizer on Hermitian GF(4) at (0, 0): u = x + x^2
    let u_custom = hx.add(&hx.pow(2).unwrap()).unwrap();
    let param_custom = hff
        .custom_parameter(&rp00, &u_custom)
        .expect("custom param at p00");
    let jet_custom = hy.expand(&param_custom, 6).expect("expand custom param");
    assert_eq!(jet_custom.valuation(), Some(3));
    // LaurentJet::mul with a zero jet (both directions)
    let zjet = LaurentJet::zero(param_00.clone(), 0, 5);
    assert!(zjet.mul(&out_jet).expect("0*j").is_zero_to_cutoff());
    assert!(out_jet.mul(&zjet).expect("j*0").is_zero_to_cutoff());
    // RationalPlace::cmp_in_field + Place::from(rp)
    assert_ne!(rp00.cmp_in_field(&p_inf), core::cmp::Ordering::Equal);
    let pl_from_rp: funcfield::place::Place<Gf4> = rp00.clone().into();
    assert_eq!(pl_from_rp, p00);

    // 5. Non-monic SimpleExtension Newton cache warm (`series_divide` on c_n != 1) + Debug on warmed ws!
    //    (x + 1) y^2 + y + x^3 = 0 over GF(4): at x = 0, c_n(0) = 1 != 0, y^2 + y = 0 splits!
    let non_monic_biv = BivariatePolynomial::from_y_coefficients(vec![
        poly_idx::<Gf4>(&[0, 0, 0, 1]),
        Polynomial::one().unwrap(),
        poly_idx::<Gf4>(&[1, 1]),
    ]);
    let nm_ext = funcfield::field::SimpleExtension::new(non_monic_biv, limits).expect("non-monic");
    let nm_ff = FunctionField::from(nm_ext.clone());
    let nm_x0 = nm_ff.places_above_x(Elem::<Gf4>::ZERO).expect("nm x=0");
    let nm_rp = nm_x0[0].as_rational().expect("nm rat");
    let nm_param = nm_ff.canonical_parameter(&nm_rp).expect("nm param");
    let mut nm_ws = ExpansionWorkspace::<Gf4>::new();
    let mut nm_out = LaurentJet::zero(nm_param.clone(), 0, 6);
    nm_ext
        .y()
        .unwrap()
        .expand_into(&nm_param, 6, &mut nm_ws, &mut nm_out)
        .expect("non-monic newton expand_into");
    assert!(!format!("{nm_ws:?}").is_empty());

    // 6. RationalField evaluate (degree-2 finite place + P_inf), pow(-2), expand at P_inf,
    //    RR with negative finite divisor coeff and negative total degree!
    let rf2 = RationalField::<Gf2>::new().expect("P^1 GF2");
    let rff2 = FunctionField::from(rf2.clone());
    let p_deg2 = poly_u64::<Gf2>(&[1, 1, 1]); // x^2 + x + 1 irreducible over GF(2)
    let pl_deg2 = rf2.place_over(&p_deg2).expect("deg2 place");
    let p_fn = rff2
        .from_rational_function(RationalFunction::from_polynomial(p_deg2).unwrap())
        .unwrap();
    assert_eq!(
        p_fn.evaluate(&pl_deg2).expect("eval 0"),
        PlaceValue::Finite(pl_deg2.residue_field().zero())
    );
    assert_eq!(
        p_fn.inv().unwrap().evaluate(&pl_deg2).expect("eval pole"),
        PlaceValue::Pole
    );
    assert!(
        rff2.x()
            .unwrap()
            .evaluate(&pl_deg2)
            .expect("eval x")
            .is_finite()
    );

    let rf4 = RationalField::<Gf4>::new().expect("P^1 GF4");
    let rff4 = FunctionField::from(rf4.clone());
    let rx4 = rff4.x().unwrap();
    assert!(rx4.as_rational().is_some());
    assert!(rx4.as_simple().is_none());
    assert!(rx4.as_tower().is_none());
    assert_eq!(
        rx4.pow(-2).unwrap().mul(&rx4.pow(2).unwrap()).unwrap(),
        rff4.one().unwrap()
    );
    let r4_inf = rf4.infinite_place();
    assert_eq!(rx4.evaluate(r4_inf.as_place()).unwrap(), PlaceValue::Pole);
    let rx4_inv = rx4.inv().unwrap();
    assert_eq!(
        rx4_inv.evaluate_rational(&r4_inf).unwrap(),
        PlaceValue::Finite(Elem::<Gf4>::ZERO)
    );
    let rx4_unit = rx4
        .add(&rff4.constant(alpha).unwrap())
        .unwrap()
        .div(&rx4.add(&rff4.one().unwrap()).unwrap())
        .unwrap();
    assert_eq!(
        rx4_unit.evaluate_rational(&r4_inf).unwrap(),
        PlaceValue::Finite(Elem::<Gf4>::ONE)
    );
    let r4_param_inf = rff4.canonical_parameter(&r4_inf).unwrap();
    let r4_jet_inf = rx4_unit.expand(&r4_param_inf, 4).expect("P1 inf expand");
    assert_eq!(r4_jet_inf.valuation(), Some(0));
    let mut r4_ws = ExpansionWorkspace::<Gf4>::new();
    let mut r4_out = LaurentJet::zero(r4_param_inf.clone(), 0, 4);
    rff4.zero()
        .unwrap()
        .expand_into(&r4_param_inf, 4, &mut r4_ws, &mut r4_out)
        .expect("P1 zero expand_into");
    assert!(r4_out.is_zero_to_cutoff());
    let r4_p0 = rf4.finite_place(Elem::<Gf4>::ZERO).unwrap();
    let r4_div_neg_fin = Divisor::from_terms(
        &rff4,
        vec![
            (r4_inf.as_place().clone(), 4),
            (r4_p0.as_place().clone(), -2),
        ],
    )
    .unwrap();
    assert_eq!(
        rff4.riemann_roch_space(&r4_div_neg_fin, limits)
            .unwrap()
            .dimension(),
        3
    );
    let r4_div_neg = Divisor::from_place(r4_p0.as_place().clone(), -1);
    assert_eq!(
        rff4.riemann_roch_space(&r4_div_neg, limits)
            .unwrap()
            .dimension(),
        0
    );

    // 7. Degree-0 non-principal divisor on Hermitian GF(4) => empty RR space (dim 0),
    //    OnePointBasis with max_pole_order = 0, pole in to_evaluation_table, empty vanishing ideal,
    //    and DifferentialSpace::riemann_roch_space!
    let p_other = x0_places
        .iter()
        .find(|p| **p != p00)
        .expect("(0,1)")
        .clone();
    let non_princ = Divisor::from_terms(hff, vec![(p00.clone(), 1), (p_other, -1)]).unwrap();
    let empty_rr = hff
        .riemann_roch_space(&non_princ, limits)
        .expect("empty RR");
    assert_eq!(empty_rr.dimension(), 0);

    let op0 = hff
        .one_point_basis(p_inf.clone(), 0, limits)
        .expect("one_point max_pole_order = 0");
    assert_eq!(op0.space().dimension(), 1);
    let id_van = op0
        .vanishing_ideal_basis(&[])
        .expect("empty vanishing ideal");
    assert_eq!(id_van.shape(), (2, 2));
    let op3 = hff
        .one_point_basis(p_inf.clone(), 3, limits)
        .expect("one_point max_pole_order = 3");
    assert!(matches!(
        op3.to_evaluation_table(core::slice::from_ref(&p_inf), limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        op3.vanishing_ideal_basis(core::slice::from_ref(&p_inf)),
        Err(Error::InvalidCurveParameters { .. })
    ));

    let om0 = hff
        .differential_space(&Divisor::zero(hff), limits)
        .expect("Omega(0)");
    assert_eq!(om0.riemann_roch_space().dimension(), 1);

    // 8. Hyperelliptic & Kummer with no unique rational pole (`pole = None`),
    //    places_of_degree(2) infinite branch, and max_places ResourceLimit!
    //    y^2 = 2 x^4 + 1 over F_5 (2 is non-square => 1 infinite place of degree 2!)
    let hyp_inf2 = hyperelliptic::<Fp5>(
        Polynomial::zero(),
        poly_u64::<Fp5>(&[1, 0, 0, 0, 2]),
        limits,
    )
    .expect("y^2 = 2x^4 + 1 / F5");
    assert!(hyp_inf2.distinguished_pole().is_none());
    let deg2_pls = hyp_inf2
        .field()
        .places_of_degree(2, limits)
        .expect("deg 2 places");
    assert!(deg2_pls.iter().any(|p| p.is_infinite()));
    // y^2 = x^4 + 1 over F_5 (1 is square => 2 rational infinite places => pole = None!)
    let kum_inf2 =
        kummer::<Fp5>(2, poly_u64::<Fp5>(&[1, 0, 0, 0, 1]), limits).expect("y^2 = x^4 + 1 / F5");
    assert!(kum_inf2.distinguished_pole().is_none());
    // Trigger max_places limit in places_of_degree(1) AND places_of_degree(2)!
    let tight1 = Limits::default().with_max_places(1);
    let tight5 = Limits::default().with_max_places(5);
    assert!(matches!(
        hff.places_of_degree(1, tight1),
        Err(Error::ResourceLimit { .. })
    ));
    assert!(matches!(
        hff.places_of_degree(1, tight5),
        Err(Error::ResourceLimit {
            resource: "place count",
            ..
        })
    ));
    assert!(matches!(
        rff4.places_of_degree(2, tight1),
        Err(Error::ResourceLimit { .. })
    ));
    assert!(matches!(
        rff4.places_of_degree(2, tight5),
        Err(Error::ResourceLimit { .. })
    ));

    // 9. TowerStep::from_bivariate General fallback + intermediate finite pullback/pushforward
    //    + TowerElement::as_constant and from_terms edge cases!
    let gen_biv = BivariatePolynomial::from_y_coefficients(vec![
        Polynomial::one().unwrap(),
        poly_idx::<Gf4>(&[0, 1]), // x * y (not equal to c_n = 1 and not zero => General fallback!)
        Polynomial::one().unwrap(),
    ]);
    let st_gen_biv = TowerStep::from_bivariate(gen_biv).expect("general fallback");
    assert_eq!(st_gen_biv.degree(), 2);

    let gs2 = garcia_stichtenoth_wild::<Gf4>(2, limits).expect("GS96 h=2");
    let tw2 = gs2.field().as_tower().expect("tower");
    let l1_ff = tw2.level_field(1);
    let l1_x0 = l1_ff.places_above_x(Elem::<Gf4>::ZERO).expect("l1 x0=0");
    let d_l1_fin = Divisor::from_place(l1_x0[0].clone(), 1);
    let pb_fin = tw2
        .pullback_divisor(1, &d_l1_fin, limits)
        .expect("pb finite l1->l2");
    assert_eq!(pb_fin.degree().unwrap(), 2);
    let pf_fin = tw2
        .pushforward_divisor(1, &pb_fin, limits)
        .expect("pf finite l2->l1");
    assert_eq!(pf_fin.degree().unwrap(), 2);

    let te_z = TowerElement::<Gf4>::zero(2);
    assert_eq!(te_z.as_constant(), Some(Elem::<Gf4>::ZERO));
    assert_eq!(te_z.as_rational(), None);
    let te_c = TowerElement::<Gf4>::constant(2, alpha).unwrap();
    assert_eq!(te_c.as_constant(), Some(alpha));
    let te_g = TowerElement::<Gf4>::generator(2, 1).unwrap();
    assert_eq!(te_g.as_constant(), None);
    let rf_one = RationalFunction::<Gf4>::one().unwrap();
    let rf_alpha = RationalFunction::<Gf4>::constant(alpha).unwrap();
    // Duplicate exponents cancelling to zero (1 + 1 = 0 in GF4) & summing to nonzero (1 + alpha)!
    let te_cancel = TowerElement::<Gf4>::from_terms(
        2,
        vec![
            (vec![1, 0], rf_one.clone()),
            (vec![1, 0], rf_one.clone()),
            (vec![0, 1], rf_one.clone()),
            (vec![0, 1], rf_alpha),
            (vec![0, 0], RationalFunction::zero().unwrap()),
        ],
    )
    .expect("merge dup terms");
    assert_eq!(te_cancel.terms().len(), 1);
    assert!(matches!(
        TowerElement::<Gf4>::from_terms(2, vec![(vec![0], rf_one)]),
        Err(Error::InvalidPolynomial { .. })
    ));
}

#[test]
fn pass_c_edge_and_deg1_simple_coverage() {
    let limits = Limits::default();

    // 1. Degree-1 SimpleExtension (both deg(c_n) >= k_inf and deg(c_n) < k_inf):
    //    (a) (x + 1) * y + 1 = 0  => deg(c_1) = 1 >= k_inf = 0
    //    (b) y + x^2 = 0          => deg(c_1) = 0 < k_inf = 2
    let deg1_a = funcfield::field::SimpleExtension::new(
        BivariatePolynomial::from_y_coefficients(vec![
            Polynomial::one().unwrap(),
            poly_idx::<Gf4>(&[1, 1]),
        ]),
        limits,
    )
    .expect("deg1 (x+1)y + 1 = 0");
    assert_eq!(deg1_a.degree(), 1);
    assert_eq!(deg1_a.genus(), 0);
    let y_a = deg1_a.y().expect("deg1_a y");
    let ff_a = deg1_a.as_function_field();
    let x0_a = ff_a.places_above_x(Elem::<Gf4>::ZERO).expect("x=0");
    assert_eq!(x0_a.len(), 1);
    assert_eq!(
        y_a.evaluate_rational(&x0_a[0].as_rational().unwrap())
            .unwrap(),
        PlaceValue::Finite(Elem::<Gf4>::ONE)
    );
    assert_eq!(ff_a.infinite_places().len(), 1);

    let deg1_b = funcfield::field::SimpleExtension::new(
        BivariatePolynomial::from_y_coefficients(vec![
            poly_idx::<Gf4>(&[0, 0, 1]),
            Polynomial::one().unwrap(),
        ]),
        limits,
    )
    .expect("deg1 y + x^2 = 0");
    let ff_b = deg1_b.as_function_field();
    assert_eq!(ff_b.infinite_places().len(), 1);
    assert_eq!(
        deg1_b
            .y()
            .unwrap()
            .valuation(&ff_b.infinite_places()[0])
            .unwrap(),
        Valuation::Finite(-2)
    );

    // 2. PlaceKey::place_degree() on finite & infinite places + AdditiveFibres::base_xs()!
    let herm = hermitian::<Gf4>(limits).expect("Hermitian GF4");
    let hff = herm.field();
    let p_inf = herm.distinguished_pole().expect("P_inf").clone();
    assert_eq!(p_inf.key().place_degree(), 1);
    let p_fin = hff.places_above_x(Elem::<Gf4>::ZERO).unwrap()[0].clone();
    assert_eq!(p_fin.key().place_degree(), 1);
    let fibres = AdditiveFibres::from_field(hff, limits).expect("fibres");
    assert_eq!(fibres.base_xs().len(), 4);

    // 3. Tower valuation adaptive cutoff doubling (v = 15 >= initial cutoff 12)!
    let gs1 = garcia_stichtenoth_wild::<Gf4>(1, limits).expect("GS96 h=1");
    let ff_gs1 = gs1.field();
    let p_gs1_0 = ff_gs1.places_above_x(Elem::<Gf4>::ZERO).unwrap()[0].clone();
    let x0_pow15 = ff_gs1.x().unwrap().pow(15).expect("x_0^15");
    assert_eq!(x0_pow15.valuation(&p_gs1_0).unwrap(), Valuation::Finite(15));

    // 4. LocalJetMap on 0-dimensional space (from_jet zero vs nonzero) + valuation < start!
    let x0_places = hff.places_above_x(Elem::<Gf4>::ZERO).unwrap();
    let non_princ = Divisor::from_terms(
        hff,
        vec![(x0_places[0].clone(), 1), (x0_places[1].clone(), -1)],
    )
    .unwrap();
    let empty_rr = hff.riemann_roch_space(&non_princ, limits).unwrap();
    let rp0 = x0_places[0].as_rational().unwrap();
    let param0 = hff.canonical_parameter(&rp0).unwrap();
    let empty_jm = empty_rr.local_jet_map(param0.clone(), limits).unwrap();
    assert_eq!(empty_jm.injective_precision(), 0);
    let z_jet = LaurentJet::zero(param0.clone(), 0, 2);
    assert!(empty_jm.from_jet(&z_jet).unwrap().is_some());
    let nz_jet = hff.one().unwrap().expand(&param0, 2).unwrap();
    assert!(empty_jm.from_jet(&nz_jet).unwrap().is_none());
    // Non-empty jet map: jet with valuation < start returns Ok(None)!
    let rr_pos = hff
        .riemann_roch_space(&Divisor::from_place(p_inf.as_place().clone(), 2), limits)
        .unwrap();
    let jm_pos = rr_pos.local_jet_map(param0.clone(), limits).unwrap();
    let pole_jet = hff.x().unwrap().inv().unwrap().expand(&param0, 4).unwrap();
    assert!(jm_pos.from_jet(&pole_jet).unwrap().is_none());

    // 5. Intermediate wild Artin-Schreier pole order divisible by p (r = 4, m = 2 => 2 % 2 == 0)!
    let bad_wild = TowerStep::<Gf4>::artin_schreier(
        4,
        poly_idx::<Gf4>(&[0, 0, 1]),
        Polynomial::one().unwrap(),
    )
    .expect("AS r=4, rhs=x^2");
    assert!(matches!(
        RecursiveTower::new(vec![bad_wild], limits),
        Err(Error::InvalidTower { level: 1, .. })
    ));
}
