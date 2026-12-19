//! Reference-counted opaque provenance tokens checked via `Arc::ptr_eq`.
//!
//! Zero global mutable state, zero interior mutability, ABA-free as long as
//! any referencing handle remains alive.

use alloc::sync::Arc;

/// Opaque field identity token shared across all handles belonging to one
/// constructed function field.
#[derive(Clone, Debug)]
pub(crate) struct FieldToken(Arc<()>);

impl FieldToken {
    pub(crate) fn new() -> Self {
        Self(Arc::new(()))
    }

    #[inline]
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Opaque space identity token shared between a `RiemannRochSpace` and its
/// `Coordinates` / `EvaluationPlan` / `LocalJetMap`.
#[derive(Clone, Debug)]
pub(crate) struct SpaceToken(Arc<()>);

impl SpaceToken {
    pub(crate) fn new() -> Self {
        Self(Arc::new(()))
    }

    #[inline]
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Opaque local-parameter identity token shared between a `LocalParameter` and
/// every `LaurentJet` expanded in that parameter.
#[derive(Clone, Debug)]
pub(crate) struct ParamToken(Arc<()>);

impl ParamToken {
    pub(crate) fn new() -> Self {
        Self(Arc::new(()))
    }

    #[inline]
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Assert two handles belong to the same function field (`E3` panic).
#[track_caller]
#[inline]
pub(crate) fn assert_same_field(op: &str, left: &FieldToken, right: &FieldToken) {
    assert!(
        left.same(right),
        "{op}: operands belong to different function fields"
    );
}

/// Assert two handles belong to the same Riemann–Roch space (`E3` panic).
#[track_caller]
#[inline]
pub(crate) fn assert_same_space(op: &str, left: &SpaceToken, right: &SpaceToken) {
    assert!(
        left.same(right),
        "{op}: coordinates belong to a different Riemann-Roch space"
    );
}

/// Assert two local jets share the same local parameter (`E3` panic).
#[track_caller]
#[inline]
pub(crate) fn assert_same_param(op: &str, left: &ParamToken, right: &ParamToken) {
    assert!(
        left.same(right),
        "{op}: Laurent jets use different local parameters"
    );
}
