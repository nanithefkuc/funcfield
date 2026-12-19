//! Riemann–Roch spaces, tagged coordinate vectors, zero-allocation prepared
//! evaluation plans, local jet maps, and one-point Weierstrass Apéry bases
//! exporting `order-domain` structures.

pub(crate) mod coords;
pub(crate) mod eval;
pub(crate) mod jet_map;
pub(crate) mod one_point;
pub(crate) mod rr;

pub use coords::Coordinates;
pub use eval::{EvaluationPlan, EvaluationWorkspace};
pub use jet_map::LocalJetMap;
pub use one_point::OnePointBasis;
pub use rr::RiemannRochSpace;
