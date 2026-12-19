//! Criterion benchmarks for `funcfield`.

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::{Elem, FieldElem, FiniteField, binary};
use funcfield::curves::{garcia_stichtenoth_wild, hermitian, klein_quartic};
use funcfield::divisor::Divisor;
use funcfield::params::Limits;
use funcfield::place::{ExpansionWorkspace, LaurentJet};
use funcfield::space::EvaluationWorkspace;

type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;

fn bench_hermitian_gf16(c: &mut Criterion) {
    let limits = Limits::default();
    let curve = hermitian::<Gf16>(limits).expect("Hermitian over GF(16)");
    let field = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();

    c.bench_function("hermitian_gf16_construct", |b| {
        b.iter(|| black_box(hermitian::<Gf16>(limits).expect("construct")));
    });

    let div = Divisor::from_place(p_inf.as_place().clone(), 20);
    c.bench_function("hermitian_gf16_rr_20", |b| {
        b.iter(|| black_box(field.riemann_roch_space(&div, limits).expect("RR")));
    });

    let space = field.riemann_roch_space(&div, limits).expect("RR");
    let rat_places: Vec<_> = field
        .rational_places(limits)
        .expect("rational places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    let plan = space
        .evaluation_plan(rat_places.clone(), limits)
        .expect("eval plan");
    let coords: Vec<Elem<Gf16>> = (0..space.dimension())
        .map(|i| Elem::<Gf16>::from_index((i % 15 + 1) as u128).expect("elem"))
        .collect();
    let tagged = space.coordinates(&coords);
    let mut ws = EvaluationWorkspace::<Gf16>::with_capacity(plan.point_count()).expect("ws");
    let mut out = vec![Elem::<Gf16>::ZERO; plan.point_count()];

    c.bench_function("hermitian_gf16_eval_plan_64pts", |b| {
        b.iter(|| {
            plan.evaluate_into(black_box(&tagged), &mut ws, &mut out)
                .expect("eval");
            black_box(&out);
        });
    });

    let p0 = rat_places[0].clone();
    let param = field.canonical_parameter(&p0).expect("param");
    let func = space.reconstruct(&tagged).expect("func");
    let mut exp_ws = ExpansionWorkspace::<Gf16>::new();
    let mut jet = LaurentJet::zero(param.clone(), 0, 16);
    func.expand_into(&param, 16, &mut exp_ws, &mut jet)
        .expect("warm");

    c.bench_function("hermitian_gf16_newton_jet_16", |b| {
        b.iter(|| {
            func.expand_into(black_box(&param), 16, &mut exp_ws, &mut jet)
                .expect("expand");
            black_box(&jet);
        });
    });
}

fn bench_klein_and_gs96(c: &mut Criterion) {
    let limits = Limits::default();
    c.bench_function("klein_quartic_gf16_construct", |b| {
        b.iter(|| black_box(klein_quartic::<Gf16>(limits).expect("Klein")));
    });

    let gs = garcia_stichtenoth_wild::<Gf4>(2, limits).expect("GS96 h=2");
    let p_inf = gs.distinguished_pole().expect("P_inf").clone();
    let div = Divisor::from_place(p_inf.as_place().clone(), 8);
    c.bench_function("gs96_gf4_h2_rr_8", |b| {
        b.iter(|| black_box(gs.field().riemann_roch_space(&div, limits).expect("RR")));
    });
}

criterion_group!(benches, bench_hermitian_gf16, bench_klein_and_gs96);
criterion_main!(benches);
