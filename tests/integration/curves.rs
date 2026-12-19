//! Named curve family constructors, field-compatibility E4 error reporting,
//! singular rejections, and AdditiveFibres partitioning.

use fgf::extension::{Components, Extension, ExtensionSpec, Relation};
use fgf::prime::Residue;
use fgf::{Elem, FieldElem, FiniteField, binary};
use funcfield::curves::{
    AdditiveFibres, Family, artin_schreier, c_ab, elliptic, garcia_stichtenoth_tame,
    garcia_stichtenoth_wild, hermitian, hyperelliptic, klein_quartic, kummer, norm_trace,
    projective_line, suzuki,
};
use funcfield::error::Error;
use funcfield::params::Limits;
use poly_ring::poly::{BivariatePolynomial, Polynomial};

type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
type Gf8 = FiniteField<2, 3, binary::Polynomial<0b1011>>;
type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;
type Fp3 = FiniteField<3, 1, Residue>;
type Fp5 = FiniteField<5, 1, Residue>;
type Fp7 = FiniteField<7, 1, Residue>;

struct Gf9Spec;
impl ExtensionSpec<2> for Gf9Spec {
    type Base = Fp3;
    type Storage = Components;
    const NAME: &'static str = "GF(9)";
    const RELATION: Relation = Relation::from_coordinates(&[1, 0]); // t^2 + 1
}
type Gf9 = FiniteField<3, 2, Extension<Gf9Spec, 2>>;

fn poly_u64<F: fgf::FieldBuffer>(coeffs: &[u64]) -> Polynomial<F> {
    let elems: Vec<_> = coeffs
        .iter()
        .map(|&v| Elem::<F>::from_residue(v).expect("residue"))
        .collect();
    Polynomial::from_coefficients(&elems).expect("poly")
}

#[test]
fn projective_line_elliptic_and_hyperelliptic_constructors() {
    let limits = Limits::default();

    let p1 = projective_line::<Fp5>().expect("P^1");
    assert_eq!(p1.family(), Family::ProjectiveLine);
    assert_eq!(p1.genus(), 0);
    assert!(p1.distinguished_pole().is_some());

    // Singular Weierstrass y^2 = x^3 rejected via Tate discriminant in char 2, 3, 5!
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
    assert!(matches!(
        elliptic::<Gf4>(
            Elem::<Gf4>::ZERO,
            Elem::<Gf4>::ZERO,
            Elem::<Gf4>::ZERO,
            Elem::<Gf4>::ZERO,
            Elem::<Gf4>::ONE,
            limits,
        ),
        Err(Error::SingularModel { .. })
    ));

    // Smooth elliptic over F5: y^2 = x^3 + x + 1.
    let e5 = elliptic::<Fp5>(
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ONE,
        Elem::<Fp5>::ONE,
        limits,
    )
    .expect("smooth elliptic over F5");
    assert_eq!(e5.family(), Family::Elliptic);
    assert_eq!(e5.genus(), 1);
    assert!(e5.distinguished_pole().is_some());

    // Smooth genus-2 hyperelliptic over F5: y^2 = x^5 + x + 1.
    let hyp = hyperelliptic::<Fp5>(
        Polynomial::zero(),
        poly_u64::<Fp5>(&[1, 1, 0, 0, 0, 1]),
        limits,
    )
    .expect("genus-2 hyperelliptic");
    assert_eq!(hyp.family(), Family::Hyperelliptic);
    assert_eq!(hyp.genus(), 2);
    assert!(hyp.distinguished_pole().is_some());

    // Singular hyperelliptic y^2 = x^2(x^3 + 1) rejected as SingularModel.
    assert!(matches!(
        hyperelliptic::<Fp5>(
            Polynomial::zero(),
            poly_u64::<Fp5>(&[0, 0, 1, 0, 0, 1]),
            limits,
        ),
        Err(Error::SingularModel { .. })
    ));
}

#[test]
fn cab_artin_schreier_and_kummer_constructors() {
    let limits = Limits::default();

    // Smooth C_{3, 4}: y^3 + y = x^4 over F5? Check g = (3-1)(4-1)/2 = 3.
    let cab_eq = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[0, 0, 0, 0, 4]), // -x^4
        poly_u64::<Fp5>(&[1]),             // +y
        Polynomial::zero(),
        poly_u64::<Fp5>(&[1]), // +y^3
    ]);
    let cab = c_ab::<Fp5>(cab_eq, 3, 4, limits).expect("C_{3,4}");
    assert_eq!(cab.family(), Family::Cab);
    assert_eq!(cab.genus(), 3);
    assert!(cab.distinguished_pole().is_some());

    // Invalid C_{2, 4} (gcd != 1).
    let bad_cab = BivariatePolynomial::from_y_coefficients(vec![
        poly_u64::<Fp5>(&[0, 0, 0, 0, 1]),
        Polynomial::zero(),
        poly_u64::<Fp5>(&[1]),
    ]);
    assert!(matches!(
        c_ab::<Fp5>(bad_cab, 2, 4, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));

    // Artin-Schreier y^2 + y = x^5 over GF(4) (g = (2-1)(5-1)/2 = 2).
    let as_curve = artin_schreier::<Gf4>(2, poly_u64::<Gf4>(&[0, 0, 0, 0, 0, 1]), limits)
        .expect("AS over GF(4)");
    assert_eq!(as_curve.family(), Family::ArtinSchreier);
    assert_eq!(as_curve.genus(), 2);

    // Artin-Schreier rejects wrong r or p | deg(f).
    assert!(matches!(
        artin_schreier::<Fp5>(2, poly_u64::<Fp5>(&[0, 0, 0, 1]), limits),
        Err(Error::UnsupportedField { .. })
    ));
    assert!(matches!(
        artin_schreier::<Gf4>(2, poly_u64::<Gf4>(&[0, 0, 1]), limits),
        Err(Error::InvalidCurveParameters { .. })
    ));

    // Kummer y^3 = x^2 + 1 over F5 (gcd(3, 5) = 1, g = 1).
    let kum = kummer::<Fp5>(3, poly_u64::<Fp5>(&[1, 0, 1]), limits).expect("Kummer over F5");
    assert_eq!(kum.family(), Family::Kummer);
    assert_eq!(kum.genus(), 1);

    // Kummer rejects char | degree.
    assert!(matches!(
        kummer::<Fp3>(3, poly_u64::<Fp3>(&[1, 1]), limits),
        Err(Error::UnsupportedField { .. })
    ));
}

#[test]
fn hermitian_norm_trace_suzuki_and_klein_quartic_with_field_checks() {
    let limits = Limits::default();

    // Hermitian over GF(4): g = 1, 9 rational places.
    let h4 = hermitian::<Gf4>(limits).expect("Hermitian GF(4)");
    assert_eq!(h4.family(), Family::Hermitian);
    assert_eq!(h4.genus(), 1);
    assert_eq!(h4.field().rational_places(limits).expect("places").len(), 9);

    // Hermitian over odd-characteristic GF(9): q = 3, g = 3, 28 rational places!
    let h9 = hermitian::<Gf9>(limits).expect("Hermitian GF(9)");
    assert_eq!(h9.genus(), 3);
    assert_eq!(
        h9.field().rational_places(limits).expect("places").len(),
        28
    );

    // Hermitian over GF(16): q = 4, g = 6, 65 rational places + AdditiveFibres = 16 fibres of 4!
    let h16 = hermitian::<Gf16>(limits).expect("Hermitian GF(16)");
    assert_eq!(h16.genus(), 6);
    let fibres = AdditiveFibres::from_field(h16.field(), limits).expect("fibres");
    assert_eq!(fibres.fibre_count(), 16);
    assert_eq!(fibres.total_places(), 64);
    for i in 0..fibres.fibre_count() {
        assert_eq!(fibres.fibre(i).len(), 4);
    }
    assert_eq!(
        fibres.fibre_above(Elem::<Gf16>::ZERO).map(<[_]>::len),
        Some(4)
    );
    assert_eq!(fibres.flatten().len(), 64);

    // Hermitian rejects odd-degree field GF(8).
    assert!(matches!(
        hermitian::<Gf8>(limits),
        Err(Error::UnsupportedField {
            family: "hermitian",
            ..
        })
    ));

    // Norm-Trace over GF(8) (r = 3, q = 2): y^4 + y^2 + y = x^7, g = (4-1)(7-1)/2 = 9, 33 rational places!
    let nt8 = norm_trace::<Gf8>(3, limits).expect("Norm-Trace GF(8), r=3");
    assert_eq!(nt8.family(), Family::NormTrace);
    assert_eq!(nt8.genus(), 9);
    assert_eq!(
        nt8.field().rational_places(limits).expect("places").len(),
        33
    );

    assert!(matches!(
        norm_trace::<Gf8>(2, limits),
        Err(Error::UnsupportedField {
            family: "norm_trace",
            ..
        })
    ));

    // Suzuki over GF(8) (q = 8, q0 = 2): g = 2 * 7 = 14, q^2 + 1 = 65 rational places!
    let sz8 = suzuki::<Gf8>(limits).expect("Suzuki GF(8)");
    assert_eq!(sz8.family(), Family::Suzuki);
    assert_eq!(sz8.genus(), 14);
    assert_eq!(
        sz8.field().rational_places(limits).expect("places").len(),
        65
    );
    let sz_fibres = AdditiveFibres::from_field(sz8.field(), limits).expect("Suzuki fibres");
    assert_eq!(sz_fibres.fibre_count(), 8);
    assert_eq!(sz_fibres.total_places(), 64);

    // Suzuki rejects non-binary or even-degree binary fields via E4 UnsupportedField (no BinaryField bound!).
    assert!(matches!(
        suzuki::<Gf4>(limits),
        Err(Error::UnsupportedField {
            family: "suzuki",
            ..
        })
    ));
    assert!(matches!(
        suzuki::<Fp5>(limits),
        Err(Error::UnsupportedField {
            family: "suzuki",
            ..
        })
    ));

    // Klein quartic over F5 (g = 3, two infinite places e = 1, 2) and rejected over F7!
    let k5 = klein_quartic::<Fp5>(limits).expect("Klein F5");
    assert_eq!(k5.family(), Family::KleinQuartic);
    assert_eq!(k5.genus(), 3);
    assert_eq!(k5.field().infinite_places().len(), 2);
    let mut inf_e: Vec<usize> = k5
        .field()
        .infinite_places()
        .iter()
        .map(|p| p.ramification_index())
        .collect();
    inf_e.sort_unstable();
    assert_eq!(inf_e, vec![1, 2]);
    assert!(matches!(
        klein_quartic::<Fp7>(limits),
        Err(Error::UnsupportedField {
            family: "klein_quartic",
            ..
        })
    ));

    // GS96 wild & tame field checks.
    assert!(matches!(
        garcia_stichtenoth_wild::<Gf8>(1, limits),
        Err(Error::UnsupportedField {
            family: "garcia_stichtenoth_wild",
            ..
        })
    ));
    assert!(matches!(
        garcia_stichtenoth_wild::<Gf4>(0, limits),
        Err(Error::InvalidCurveParameters { .. })
    ));
    assert!(matches!(
        garcia_stichtenoth_tame::<Gf4>(1, limits),
        Err(Error::UnsupportedField {
            family: "garcia_stichtenoth_tame",
            ..
        })
    ));
}
