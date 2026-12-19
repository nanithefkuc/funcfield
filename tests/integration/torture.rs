//! Large prime field laziness (`Mersenne31`, `Goldilocks`) and frozen `X7`
//! wire-determinism fixtures.

use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldElem, FiniteField, binary};
use funcfield::curves::{elliptic, hermitian, klein_quartic, suzuki};
use funcfield::divisor::Divisor;
use funcfield::error::Error;
use funcfield::params::Limits;

type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
type Gf8 = FiniteField<2, 3, binary::Polynomial<0b1011>>;
type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;

#[test]
fn large_prime_fields_mersenne31_and_goldilocks_stay_lazy_and_exact() {
    let limits = Limits::default();

    // 1. Elliptic curve y^2 = x^3 + x + 1 over Mersenne31 (p = 2^31 - 1).
    let em31 = elliptic::<Mersenne31>(
        Elem::<Mersenne31>::ZERO,
        Elem::<Mersenne31>::ZERO,
        Elem::<Mersenne31>::ZERO,
        Elem::<Mersenne31>::ONE,
        Elem::<Mersenne31>::ONE,
        limits,
    )
    .expect("elliptic over Mersenne31");
    assert_eq!(em31.genus(), 1);
    let ff_m = em31.field();
    // Bounded rational_places MUST reject with ResourceLimit immediately (zero sweep)!
    assert!(matches!(
        ff_m.rational_places(limits),
        Err(Error::ResourceLimit { .. })
    ));
    // On-demand fibre splitting over x = 0: y^2 = 1 => TWO rational places (0, 1) and (0, -1)!
    let f0 = ff_m
        .places_above_x(Elem::<Mersenne31>::ZERO)
        .expect("places above x=0");
    assert_eq!(f0.len(), 2);
    assert_eq!(f0[0].degree(), 1);
    assert_eq!(f0[1].degree(), 1);
    // Exact principal divisor and Riemann-Roch space work without enumerating places!
    let p_inf = em31.distinguished_pole().expect("P_inf").as_place().clone();
    let sp = ff_m
        .riemann_roch_space(&Divisor::from_place(p_inf, 5), limits)
        .expect("L(5 P_inf) over Mersenne31");
    assert_eq!(sp.dimension(), 5);
    assert_eq!(sp.pole_orders(), &[0, 2, 3, 4, 5]);
    assert_eq!(
        ff_m.x()
            .expect("x")
            .principal_divisor(limits)
            .expect("(x)")
            .degree()
            .expect("deg"),
        0
    );

    // 2. Klein quartic y^3 + x^3 y + x = 0 over Goldilocks (p = 2^64 - 2^32 + 1)!
    let kg = klein_quartic::<Goldilocks>(limits).expect("Klein over Goldilocks");
    assert_eq!(kg.genus(), 3);
    assert_eq!(kg.field().infinite_places().len(), 2);
    assert!(matches!(
        kg.field().rational_places(limits),
        Err(Error::ResourceLimit { .. })
    ));
    let f0_g = kg
        .field()
        .places_above_x(Elem::<Goldilocks>::ZERO)
        .expect("fibre above 0");
    assert_eq!(f0_g.len(), 1);
    assert_eq!(f0_g[0].ramification_index(), 3);
    let wx_g = kg.field().canonical_divisor().expect("W_x over Goldilocks");
    assert_eq!(wx_g.degree().expect("deg W_x"), 4);
}

#[test]
fn frozen_x7_place_ordering_and_ambient_rref_monomial_basis() {
    let limits = Limits::default();

    // 1. Place ordering on Hermitian GF(4): finite places sorted by alpha.to_index(),
    //    infinite place strictly last!
    let h4 = hermitian::<Gf4>(limits).expect("H(GF4)");
    let rats = h4.field().rational_places(limits).expect("places");
    assert_eq!(rats.len(), 9);
    for w in rats.windows(2) {
        assert!(
            w[0].key() < w[1].key(),
            "rational_places must be strictly sorted"
        );
    }
    assert!(rats[8].is_infinite());
    // Finite x-coordinates must appear in nondecreasing to_index() order: 0,0, 1,1, 2,2, 3,3!
    let xs: Vec<u128> = rats[..8]
        .iter()
        .map(|p| p.x_coordinate().expect("fin").to_index())
        .collect();
    assert_eq!(xs, vec![0, 0, 1, 1, 2, 2, 3, 3]);

    // 2. Canonical monomial basis on Hermitian GF(16) L(10 P_inf):
    //    pole orders: 0 (1), 4 (x), 5 (y), 8 (x^2), 9 (x*y), 10 (y^2)!
    let h16 = hermitian::<Gf16>(limits).expect("H(GF16)");
    let ff = h16.field();
    let p_inf = h16.distinguished_pole().expect("P_inf").as_place().clone();
    let sp = ff
        .riemann_roch_space(&Divisor::from_place(p_inf, 10), limits)
        .expect("L(10 P_inf)");
    let x = ff.x().expect("x");
    let y = ff.as_simple().expect("simple").y().expect("y");
    let expected = vec![
        ff.one().expect("1"),
        x.clone(),
        y.clone(),
        x.mul(&x).expect("x^2"),
        x.mul(&y).expect("x*y"),
        y.mul(&y).expect("y^2"),
    ];
    assert_eq!(sp.pole_orders(), &[0, 4, 5, 8, 9, 10]);
    assert_eq!(
        sp.basis(),
        expected.as_slice(),
        "X7 ambient flag RREF must preserve exact monomial basis 1, x, y, x^2, xy, y^2"
    );

    // 3. Cross-check Suzuki GF(8) L(12 P_inf) exact canonical basis [1, x, y, x^5 + y^4]!
    let sz8 = suzuki::<Gf8>(limits).expect("Suzuki GF(8)");
    let ff_s = sz8.field();
    let pinf_s = sz8.distinguished_pole().expect("P_inf").as_place().clone();
    let sp_s = ff_s
        .riemann_roch_space(&Divisor::from_place(pinf_s, 12), limits)
        .expect("L(12 P_inf)");
    let xs_fn = ff_s.x().expect("x");
    let ys_fn = ff_s.as_simple().expect("simple").y().expect("y");
    let zs_fn = xs_fn
        .pow(5)
        .expect("x^5")
        .add(&ys_fn.pow(4).expect("y^4"))
        .expect("x^5 + y^4");
    assert_eq!(sp_s.pole_orders(), &[0, 8, 10, 12]);
    assert_eq!(sp_s.basis(), &[ff_s.one().expect("1"), xs_fn, ys_fn, zs_fn]);
}
