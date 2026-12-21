//! Zero-allocation steady-state proof (`A4`) using a test-only counting global
//! allocator (ledgered in `UNSAFE.md`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use fgf::{Elem, FieldElem, FiniteField, binary};
use funcfield::curves::{hermitian, projective_line};
use funcfield::divisor::Divisor;
use funcfield::params::Limits;
use funcfield::place::{ExpansionWorkspace, LaurentJet};
use funcfield::space::EvaluationWorkspace;

type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;

struct CountingAllocator;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

#[allow(unsafe_code)]
// SINCE: Test-only global allocator delegating directly to `std::alloc::System`
// without altering layout, alignment, or lifetime invariants.
// THUS: `GlobalAlloc` safety preconditions are forwarded unchanged to `System`.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded directly to `System::alloc` with identical `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded directly to `System::dealloc` with identical `ptr` and `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded directly to `System::realloc` with identical arguments.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocs(f: impl FnOnce()) -> usize {
    let before = ALLOC_CALLS.load(Ordering::SeqCst);
    f();
    let after = ALLOC_CALLS.load(Ordering::SeqCst);
    after - before
}

#[test]
fn warmed_evaluation_plan_and_newton_jet_allocate_nothing() {
    let limits = Limits::default();
    let curve = hermitian::<Gf16>(limits).expect("Hermitian GF(16)");
    let field = curve.field();
    let p_inf = curve.distinguished_pole().expect("P_inf").clone();
    let div = Divisor::from_place(p_inf.as_place().clone(), 16);
    let space = field.riemann_roch_space(&div, limits).expect("RR");
    let places: Vec<_> = field
        .rational_places(limits)
        .expect("rational places")
        .into_iter()
        .filter(|p| p != &p_inf)
        .collect();
    let plan = space
        .evaluation_plan(places.clone(), limits)
        .expect("eval plan");

    let raw_coords: Vec<Elem<Gf16>> = (0..space.dimension())
        .map(|i| Elem::<Gf16>::from_index((i % 15 + 1) as u128).expect("elem"))
        .collect();
    let coords = space.coordinates(&raw_coords);
    let mut eval_ws = EvaluationWorkspace::<Gf16>::with_capacity(plan.point_count()).expect("ws");
    let mut eval_out = vec![Elem::<Gf16>::ZERO; plan.point_count()];

    // Warm evaluation plan.
    plan.evaluate_into(&coords, &mut eval_ws, &mut eval_out)
        .expect("warm eval");

    let eval_allocs = measure_allocs(|| {
        for _ in 0..8 {
            plan.evaluate_into(&coords, &mut eval_ws, &mut eval_out)
                .expect("steady eval");
            plan.evaluate_slice_into(&raw_coords, &mut eval_ws, &mut eval_out)
                .expect("steady slice eval");
            plan.basis_values_into(0, &mut eval_out);
        }
    });
    assert_eq!(
        eval_allocs, 0,
        "warmed EvaluationPlan paths must allocate zero times"
    );

    // Warm rational Newton jet expansion on Hermitian curve.
    let p0 = places[0].clone();
    let param = field.canonical_parameter(&p0).expect("canonical param");
    let func = space.reconstruct(&coords).expect("func");
    let mut exp_ws = ExpansionWorkspace::<Gf16>::new();
    let mut jet = LaurentJet::zero(param.clone(), 0, 16);
    func.expand_into(&param, 16, &mut exp_ws, &mut jet)
        .expect("warm expand");

    let mut win_out = vec![Elem::<Gf16>::ZERO; 16];
    func.expand_window_into(&param, 0, 16, &mut exp_ws, &mut win_out)
        .expect("warm window");

    let jet_allocs = measure_allocs(|| {
        for _ in 0..8 {
            func.expand_into(&param, 16, &mut exp_ws, &mut jet)
                .expect("steady expand");
            func.expand_window_into(&param, 0, 16, &mut exp_ws, &mut win_out)
                .expect("steady window");
        }
    });
    assert_eq!(
        jet_allocs, 0,
        "warmed rational Newton ExpansionWorkspace paths must allocate zero times"
    );

    // Warm LocalJetMap::jets_into.
    let jet_map = space
        .local_jet_map(param.clone(), limits)
        .expect("local jet map");
    let mut jm_out = vec![Elem::<Gf16>::ZERO; jet_map.injective_precision()];
    let jm_allocs = measure_allocs(|| {
        for _ in 0..8 {
            jet_map.jets_into(&coords, &mut jm_out);
        }
    });
    assert_eq!(
        jm_allocs, 0,
        "LocalJetMap::jets_into must allocate zero times"
    );

    // Also verify zero-alloc expansion on RationalField.
    let p1 = projective_line::<Gf16>().expect("P^1");
    let p1_field = p1.field();
    let p1_places = p1_field.rational_places(limits).expect("P^1 places");
    let p1_fin = p1_places[1].clone();
    let p1_param = p1_field.canonical_parameter(&p1_fin).expect("p1 param");
    let x = p1_field.x().expect("x");
    let f_p1 = x
        .mul(&x)
        .expect("x^2")
        .add(&p1_field.one().expect("1"))
        .expect("+1");
    let mut p1_ws = ExpansionWorkspace::<Gf16>::new();
    let mut p1_jet = LaurentJet::zero(p1_param.clone(), 0, 12);
    f_p1.expand_into(&p1_param, 12, &mut p1_ws, &mut p1_jet)
        .expect("warm p1");
    let p1_allocs = measure_allocs(|| {
        for _ in 0..8 {
            f_p1.expand_into(&p1_param, 12, &mut p1_ws, &mut p1_jet)
                .expect("steady p1");
        }
    });
    assert_eq!(
        p1_allocs, 0,
        "warmed RationalField expansion must allocate zero times"
    );

    // Verify zero-alloc polar negative-cutoff and zero-cutoff expansion on RationalField.
    let alpha = p1_fin.x_coordinate().expect("alpha");
    let dx = x.sub(&p1_field.constant(alpha).expect("a")).expect("x-a");
    let dx4 = dx
        .mul(&dx)
        .expect("dx2")
        .mul(&dx)
        .expect("dx3")
        .mul(&dx)
        .expect("dx4");
    let f_pole = p1_field.one().expect("1").div(&dx4).expect("1/(x-a)^4");
    let mut pole_ws = ExpansionWorkspace::<Gf16>::new();
    let mut pole_out = vec![Elem::<Gf16>::ZERO; 4];
    f_pole
        .expand_window_into(&p1_param, -5, -1, &mut pole_ws, &mut pole_out)
        .expect("warm polar neg cutoff");
    assert_eq!(pole_out[1], Elem::<Gf16>::ONE);
    let pole_allocs = measure_allocs(|| {
        for _ in 0..8 {
            f_pole
                .expand_window_into(&p1_param, -5, -1, &mut pole_ws, &mut pole_out)
                .expect("steady polar neg cutoff");
        }
    });
    assert_eq!(
        pole_allocs, 0,
        "warmed negative-cutoff polar Newton expansion must allocate zero times"
    );
}
