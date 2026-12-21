//! Recursive tower tests:
//! - GS96 wild towers heights 1..=3 for r in {2, 3, 4} (GF(4), GF(9), GF(16)),
//! - explicit level-2 unramified regression over x_0 = 0, x_1 = b != 0 (e=1, d=0, v(x_2)=-1),
//! - bit-identical cross-check against independent `internals::force_product_hess_tower`,
//! - above-conductor GS96 L(s P_inf) computed WITHOUT dense absolute-degree Hess,
//! - candidate-box preflight `Limits::max_candidate_dimension` rejection,
//! - divisor pullback / pushforward identities,
//! - Garcia–Stichtenoth tame quadratic tower in odd characteristic.

use fgf::extension::{Components, Extension, ExtensionSpec, Relation};
use fgf::prime::Residue;
use fgf::{Elem, FieldElem, FiniteField, binary};
use funcfield::curves::{garcia_stichtenoth_tame, garcia_stichtenoth_wild};
use funcfield::divisor::Divisor;
use funcfield::error::Error;
use funcfield::field::{RecursiveTower, TowerStep};
use funcfield::params::Limits;
use funcfield::place::Valuation;
use poly_ring::poly::Polynomial;

type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;
type Fp3 = FiniteField<3, 1, Residue>;
type Fp5 = FiniteField<5, 1, Residue>;

struct Gf9Spec;
impl ExtensionSpec<2> for Gf9Spec {
    type Base = Fp3;
    type Storage = Components;
    const NAME: &'static str = "GF(9)";
    const RELATION: Relation = Relation::from_coordinates(&[1, 0]); // t^2 + 1
}
type Gf9 = FiniteField<3, 2, Extension<Gf9Spec, 2>>;

fn gs96_expected_genus(r: usize, height: usize) -> usize {
    // GS96 paper index m = height + 1:
    // m even => (r^{m/2} - 1)^2; m odd => (r^{(m+1)/2} - 1)(r^{(m-1)/2} - 1).
    let m = height + 1;
    if m.is_multiple_of(2) {
        let a = r.pow((m / 2) as u32) - 1;
        a * a
    } else {
        (r.pow(m.div_ceil(2) as u32) - 1) * (r.pow(((m - 1) / 2) as u32) - 1)
    }
}

#[test]
fn gs96_wild_genera_heights_1_to_3_for_r_2_3_4() {
    let limits = Limits::default();

    // r = 2 over GF(4): heights 1, 2, 3 => g = 1, 3, 9.
    for h in 1..=3 {
        let c = garcia_stichtenoth_wild::<Gf4>(h, limits).expect("GS96 r=2");
        assert_eq!(c.genus(), gs96_expected_genus(2, h), "GS96 r=2 h={h}");
        let tower = c.field().as_tower().expect("tower");
        for lvl in 0..=h {
            let exp = if lvl == 0 {
                0
            } else {
                gs96_expected_genus(2, lvl)
            };
            assert_eq!(tower.genus_at_level(lvl), exp);
        }
    }

    // r = 3 over GF(9): heights 1, 2, 3 => g = 4, 16, 64!
    for h in 1..=3 {
        let c = garcia_stichtenoth_wild::<Gf9>(h, limits).expect("GS96 r=3");
        assert_eq!(c.genus(), gs96_expected_genus(3, h), "GS96 r=3 h={h}");
    }

    // r = 4 over GF(16): heights 1, 2, 3 => g = 9, 45, 225!
    for h in 1..=3 {
        let c = garcia_stichtenoth_wild::<Gf16>(h, limits).expect("GS96 r=4");
        assert_eq!(c.genus(), gs96_expected_genus(4, h), "GS96 r=4 h={h}");
    }
}

#[test]
fn gs96_level2_exceptional_branch_over_x0_zero_x1_nonzero_is_unramified() {
    let limits = Limits::default();
    // For r = 2 (GF4), r = 3 (GF9), r = 4 (GF16), check height-2 fibre over x_0 = 0:
    // Above x_0 = 0:
    // - x_1 = 0 has r unramified places above it (all with v(x_2) >= 0, e = 1, d = 0),
    // - each nonzero root b of x_1^r + x_1 = 0 (there are r - 1 of them!) has
    //   r unramified places above it (total r*(r - 1) places) ALL having:
    //   e = 1, d = 0, AND v_P(x_2) == -1 (simple pole, NOT ramified)!
    verify_gs96_level2_x0_zero::<Gf4>(2, limits);
    verify_gs96_level2_x0_zero::<Gf9>(3, limits);
    verify_gs96_level2_x0_zero::<Gf16>(4, limits);
}

fn verify_gs96_level2_x0_zero<F: fgf::FieldBuffer>(r: usize, limits: Limits) {
    let c = garcia_stichtenoth_wild::<F>(2, limits).expect("GS96 h=2");
    let ff = c.field();
    let tower = ff.as_tower().expect("tower");
    let x1 = tower.generator(1).expect("x_1");
    let x2 = tower.generator(2).expect("x_2");

    let fibre0 = ff
        .places_above_x(Elem::<F>::ZERO)
        .expect("fibre over x_0=0");
    // Total degree sum over x_0 = 0 must equal r^2, with EVERY place unramified (e=1, d=0)!
    let deg_sum: usize = fibre0
        .iter()
        .map(|p| p.degree() * p.ramification_index())
        .sum();
    assert_eq!(deg_sum, r * r);

    let mut pole_x2_deg_sum = 0_usize;
    for pl in &fibre0 {
        assert_eq!(
            pl.ramification_index(),
            1,
            "every branch over x_0=0 at GS96 level 2 must be unramified (e=1)"
        );
        assert_eq!(
            pl.different_exponent(),
            0,
            "every branch over x_0=0 at GS96 level 2 must have different exponent d=0"
        );
        let v_x1 = x1.valuation(pl).expect("v(x_1)");
        let v_x2 = x2.valuation(pl).expect("v(x_2)");
        if v_x1 == Valuation::Finite(0) {
            // Exceptional x_1 = b != 0 branch: z = x_2 - b^{r+1}/t cancels both poles => v(x_2) == -1!
            assert_eq!(
                v_x2,
                Valuation::Finite(-1),
                "exceptional x_0=0, x_1=b branch must have v_P(x_2) == -1"
            );
            pole_x2_deg_sum += pl.degree();
        }
    }
    assert_eq!(
        pole_x2_deg_sum,
        r * (r - 1),
        "total degree of exceptional x_1=b branches must equal r(r-1)"
    );
}

#[test]
#[cfg(feature = "internals")]
fn gs96_relative_rr_agrees_bit_identically_with_product_hess_oracle() {
    let limits = Limits::default();

    // Height 1 (deg 2, g = 1) and Height 2 (deg 4, g = 3) and Height 3 (deg 8, g = 9) over GF(4)!
    for (h, s_values) in [
        (1_usize, vec![2_i64, 4]),
        (2, vec![4, 6, 8]),
        (3, vec![8, 12]),
    ] {
        let c = garcia_stichtenoth_wild::<Gf4>(h, limits).expect("GS96 r=2");
        let ff = c.field();
        let tower = ff.as_tower().expect("tower");
        let p_inf = c.distinguished_pole().expect("P_inf").as_place().clone();
        for s in s_values {
            let div = Divisor::from_place(p_inf.clone(), s);
            let rel_sp = ff.riemann_roch_space(&div, limits).expect("relative RR");
            let hess_sp = funcfield::internals::force_product_hess_tower(&tower, &div, limits)
                .expect("product Hess oracle");
            assert_eq!(
                rel_sp.dimension(),
                hess_sp.dimension(),
                "GS96 r=2 h={h} s={s}: dimension mismatch"
            );
            assert_eq!(
                rel_sp.pole_orders(),
                hess_sp.pole_orders(),
                "GS96 r=2 h={h} s={s}: pole order mismatch"
            );
            assert_eq!(
                rel_sp.basis(),
                hess_sp.basis(),
                "GS96 r=2 h={h} s={s}: canonical X7 bases must match bit-identically!"
            );
        }
    }

    // Also cross-check r = 3 over GF(9) height 1 (deg 3, g = 4) & r = 4 over GF(16) height 1 (deg 4, g = 9)!
    let c9 = garcia_stichtenoth_wild::<Gf9>(1, limits).expect("GS96 r=3 h=1");
    let ff9 = c9.field();
    let t9 = ff9.as_tower().expect("tower");
    let p9 = c9.distinguished_pole().expect("P_inf").as_place().clone();
    let d9 = Divisor::from_place(p9, 9);
    let r9 = ff9.riemann_roch_space(&d9, limits).expect("rel r=3");
    let h9 = funcfield::internals::force_product_hess_tower(&t9, &d9, limits).expect("hess r=3");
    assert_eq!(r9.dimension(), 9 + 1 - 4); // above conductor 2g-1 = 7 => ell(9 P_inf) = 6
    assert_eq!(r9.basis(), h9.basis());
}

#[test]
fn gs96_above_conductor_space_without_dense_absolute_degree_hess() {
    // Enforce max_extension_degree = 4 while building GS96 r = 2 height 3
    // ([K_3 : K_0] = 8 > 4, genus g = 9, conductor 2g = 18)!
    // Relative trace-dual enclosure succeeds at s = 20 (above conductor 2g = 18,
    // exact dimension ell(20 P_inf) = 20 + 1 - 9 = 12) WITHOUT ever building a
    // dense 8x8 Hess matrix, while forced product-basis Hess is blocked by the limit!
    let tight = Limits::default().with_max_extension_degree(4);
    let c = garcia_stichtenoth_wild::<Gf4>(3, tight).expect("GS96 h=3 with tight dense limit");
    assert_eq!(c.genus(), 9);
    let ff = c.field();
    let p_inf = c.distinguished_pole().expect("P_inf").as_place().clone();
    let div = Divisor::from_place(p_inf, 20);
    let sp = ff
        .riemann_roch_space(&div, tight)
        .expect("relative RR above conductor succeeds without dense Hess");
    assert_eq!(sp.dimension(), 20 + 1 - 9);

    #[cfg(feature = "internals")]
    {
        let tower = ff.as_tower().expect("tower");
        assert!(matches!(
            funcfield::internals::force_product_hess_tower(&tower, &div, tight),
            Err(Error::ResourceLimit {
                resource: "extension degree",
                required: 8,
                limit: 4,
            })
        ));
    }
}

#[test]
fn candidate_dimension_preflight_rejects_inflated_model_cleanly() {
    // Construct a shifted Artin-Schreier tower step y^2 + y = x^20 + x^10 + x^3
    // (simulating y -> y + x^{10} inflation on y^2 + y = x^3) with a tight
    // `max_candidate_dimension` ceiling and verify clean E4 ResourceLimit preflight!
    let mut coeffs = vec![Elem::<Gf4>::ZERO; 22];
    coeffs[3] = Elem::<Gf4>::ONE;
    coeffs[10] = Elem::<Gf4>::ONE;
    coeffs[20] = Elem::<Gf4>::ONE;
    let num = Polynomial::from_coefficients(&coeffs).expect("poly");
    let den = Polynomial::one().expect("1");
    let step = TowerStep::artin_schreier(2, num, den).expect("step");
    let tower = RecursiveTower::new(vec![step], Limits::default()).expect("tower");
    let ff = tower.as_function_field();
    let p_inf = ff.infinite_places()[0].clone();
    let div = Divisor::from_place(p_inf, 30);

    let tight = Limits::default().with_max_candidate_dimension(8);
    assert!(matches!(
        ff.riemann_roch_space(&div, tight),
        Err(Error::ResourceLimit {
            resource: "candidate space dimension",
            ..
        })
    ));
}

#[test]
fn tower_divisor_pullback_pushforward_and_tame_tower() {
    let limits = Limits::default();
    let c = garcia_stichtenoth_wild::<Gf4>(2, limits).expect("GS96 h=2");
    let tower = c.field().as_tower().expect("tower");
    let f0 = tower.level_field(0);
    let f1 = tower.level_field(1);
    let inf0 = f0.infinite_places()[0].clone();
    let d0 = Divisor::from_place(inf0, 3);

    // Con_{K_2/K_0}(3 P_inf,0) = 3 * 4 P_inf,2 = 12 P_inf,2 (degree 12 = 4 * 3).
    let pb = tower.pullback_divisor(0, &d0, limits).expect("pullback");
    assert_eq!(pb.degree().expect("deg"), 12);

    // Pushforward back to K_0 gives N(Con(D)) = [K_2:K_0] * D = 4 * 3 P_inf,0 = 12 P_inf,0!
    let pf0 = tower
        .pushforward_divisor(0, &pb, limits)
        .expect("pushforward to 0");
    assert_eq!(pf0, d0.scale(4).expect("4*d0"));

    // Pushforward to intermediate level K_1 gives degree 12!
    let pf1 = tower
        .pushforward_divisor(1, &pb, limits)
        .expect("pushforward to 1");
    assert!(f1.owns_divisor(&pf1));
    assert_eq!(pf1.degree().expect("deg"), 12);

    // Tame Garcia-Stichtenoth quadratic tower x_{i+1}^2 = (x_i^2 + 1) / (2 x_i) over F5!
    let tame1 = garcia_stichtenoth_tame::<Fp5>(1, limits).expect("tame h=1");
    assert_eq!(tame1.genus(), 1);
    let tame2 = garcia_stichtenoth_tame::<Fp5>(2, limits).expect("tame h=2");
    assert_eq!(tame2.genus(), 3);

    let ff_t1 = tame1.field();
    let pt1 = tame1
        .distinguished_pole()
        .expect("P_inf")
        .as_place()
        .clone();
    let dt1 = Divisor::from_place(pt1, 4);
    let sp_rel = ff_t1.riemann_roch_space(&dt1, limits).expect("tame rel RR");
    assert_eq!(sp_rel.dimension(), 4);
    #[cfg(feature = "internals")]
    {
        let tw1 = ff_t1.as_tower().expect("tower");
        let sp_hess = funcfield::internals::force_product_hess_tower(&tw1, &dt1, limits)
            .expect("tame product Hess");
        assert_eq!(sp_rel.basis(), sp_hess.basis());
    }
}

#[test]
fn wild_tower_rr_single_vector_repeated_solves_and_higher_degree_anchor() {
    let limits = Limits::default();
    let c = garcia_stichtenoth_wild::<Gf4>(2, limits).expect("GS96 h=2");
    let ff = c.field();
    let p_inf = c.distinguished_pole().expect("P_inf").as_place().clone();

    // 1-vector L(0) canonicalization and non-membership check.
    let l0 = ff
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 0), limits)
        .expect("L(0)");
    assert_eq!(l0.dimension(), 1);
    let one = ff.one().expect("1");
    assert_eq!(
        l0.coordinates_of(&one)
            .expect("ok")
            .expect("1 in L(0)")
            .as_slice(),
        &[Elem::<Gf4>::ONE]
    );
    let x2 = ff.as_tower().expect("tower").generator(2).expect("x_2");
    assert_eq!(l0.coordinates_of(&x2).expect("ok"), None);

    // Multi-level L(8 P_inf): verify repeated coordinates_of and linear combination round-trip.
    let l8 = ff
        .riemann_roch_space(&Divisor::from_place(p_inf, 8), limits)
        .expect("L(8 P_inf)");
    assert_eq!(l8.dimension(), 6);
    let mut combo = ff.zero().expect("0");
    let mut expected = Vec::with_capacity(l8.dimension());
    for (i, b) in l8.basis().iter().enumerate() {
        let sc = Elem::<Gf4>::from_index((i % 3 + 1) as u128).expect("sc");
        expected.push(sc);
        combo = combo.add(&b.scale(sc)).expect("add");
        let back = l8.coordinates_of(b).expect("ok").expect("basis in L(8)");
        assert_eq!(back.as_slice()[i], Elem::<Gf4>::ONE);
    }
    assert_eq!(
        l8.coordinates_of(&combo)
            .expect("ok")
            .expect("combo in L(8)")
            .as_slice(),
        expected.as_slice()
    );

    // Higher-degree base prime place over GF(4) exercises res_deg > 1 in flat ExtLaurent.
    let alpha = Elem::<Gf4>::from_index(2).expect("alpha");
    let quad = Polynomial::<Gf4>::from_coefficients(&[alpha, Elem::ONE, Elem::ONE]).expect("quad");
    let fibre = ff.places_over(&quad, limits).expect("quad fibre");
    let p_deg2 = fibre[0].clone();
    assert!(p_deg2.degree() >= 2);
    let div_d2 = Divisor::from_place(p_deg2, 2);
    let sp_d2 = ff.riemann_roch_space(&div_d2, limits).expect("L(2 P_deg2)");
    assert!(sp_d2.dimension() >= 1);
    for b in sp_d2.basis() {
        let c_back = sp_d2.coordinates_of(b).expect("ok").expect("member");
        assert_eq!(sp_d2.reconstruct(&c_back).expect("recon"), *b);
    }

    // Extra coverage for Tower Debug, div, neg, as_constant, and zero/high-cutoff expansions.
    assert!(format!("{ff:?}").contains("Tower"));
    assert_eq!(ff.extension_degree(), 4);
    assert_eq!(one.as_constant(), Some(Elem::<Gf4>::ONE));
    let neg_x2 = x2.neg();
    assert_eq!(x2.div(&x2).expect("x2/x2"), one);
    assert_eq!(x2.add(&neg_x2).expect("0"), ff.zero().expect("0"));
    let p_inf_rat = c.distinguished_pole().expect("P_inf").clone();
    let p_inf_param = ff.canonical_parameter(&p_inf_rat).expect("param");
    assert_eq!(
        ff.zero()
            .expect("0")
            .expand(&p_inf_param, 2)
            .expect("zero jet")
            .valuation(),
        None
    );
    assert!(
        one.expand(&p_inf_param, 0)
            .expect("cut 0")
            .is_zero_to_cutoff()
    );
    let _ = one.expand(&p_inf_param, 4).expect("cut 4");
}
