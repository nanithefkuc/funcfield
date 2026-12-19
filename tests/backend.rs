//! Fail-closed SIMD backend tier verification (`just test tiers-strict`).

#![cfg(feature = "internals")]

use fgf::prime::Mersenne31;
use fgf::{Elem, FieldElem, FiniteField, binary};
use funcfield::curves::hermitian;
use funcfield::divisor::Divisor;
use funcfield::internals::active_tier_name_for;
use funcfield::params::Limits;
use funcfield::space::EvaluationWorkspace;

type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;
type Gf256 = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;

#[test]
fn requested_tier_is_resolved_when_set() {
    use fgf::Backend;
    use funcfield::internals::active_backend_for;

    let tier_256 = active_tier_name_for::<Gf256>();
    let tier_m31 = active_tier_name_for::<Mersenne31>();
    assert_eq!(active_backend_for::<Gf256>(), fgf::backend_for::<Gf256>());
    assert_eq!(tier_256, fgf::backend_for::<Gf256>().name());
    assert_eq!(
        active_backend_for::<Mersenne31>(),
        fgf::backend_for::<Mersenne31>()
    );
    assert_eq!(tier_m31, fgf::backend_for::<Mersenne31>().name());

    if let Ok(required) = std::env::var("FUNCFIELD_REQUIRE_TIER") {
        let expected = Backend::from_name(&required)
            .unwrap_or_else(|| panic!("unknown FUNCFIELD_REQUIRE_TIER `{required}`"));
        assert_eq!(
            active_backend_for::<Gf256>(),
            expected,
            "Gf256 resolved `{tier_256}` instead of requested FUNCFIELD_REQUIRE_TIER={required}"
        );
    }
}

#[test]
fn hermitian_evaluation_matches_direct_across_tiers() {
    let limits = Limits::default();
    let curve = hermitian::<Gf16>(limits).expect("Hermitian GF(16)");
    let field = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();
    let div = Divisor::from_place(p_inf.as_place().clone(), 12);
    let space = field.riemann_roch_space(&div, limits).expect("L(12 P_inf)");
    let places: Vec<_> = field
        .rational_places(limits)
        .expect("rational places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    assert_eq!(places.len(), 64);

    let plan = space
        .evaluation_plan(places.clone(), limits)
        .expect("eval plan");
    let raw_coords: Vec<Elem<Gf16>> = (0..space.dimension())
        .map(|i| Elem::<Gf16>::from_index(((i * 3) % 15 + 1) as u128).expect("elem"))
        .collect();
    let coords = space.coordinates(&raw_coords);
    let f = space.reconstruct(&coords).expect("reconstruct");

    let mut ws = EvaluationWorkspace::<Gf16>::with_capacity(places.len()).expect("ws");
    let mut got = vec![Elem::<Gf16>::ZERO; places.len()];
    plan.evaluate_into(&coords, &mut ws, &mut got)
        .expect("evaluate_into");

    for (p, &v) in places.iter().zip(got.iter()) {
        let direct = f.evaluate_rational(p).expect("direct eval");
        assert_eq!(direct.into_finite(), Some(v));
    }
}
